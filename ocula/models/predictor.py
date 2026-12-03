"""The recurrent gaze predictor: recurrent memory over observations, a continuous next-gaze readout.

Each observation is absorbed once into a few memory slots. The readout then places the
next observation's fovea at a point anywhere in the frame. The default distribution uses the
source boxes of the patches just read (one cell per patch: fine near the gaze, coarse far
from it), so local tracking and relocation share one retinotopic map. These boxes can
overlap under a warped sensor. Cell c is drawn with probability p_c, and inside it

    z ~ Normal(mu_c, diag(sigma_c^2)),    xy = lower_c + width_c * sigmoid(z)

with mu_c = b_c + delta_c relative to the executed gaze g: b_c is the logit of g's position
within cell c, held one source pixel inside the cell, so delta = 0 in g's own cell keeps the
gaze and elsewhere starts at the cell's side nearest g. The joint cell-and-point density
is exact (the sigmoid's Jacobian included). Each cell's query starts from its patch and
reads the memory, the observation's tokens and every patch at its true source position and size,
through windows centred on the cell and scaled by its size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ocula.models.layers import CrossBlock, FourierFeatures, MemoryBlock

if TYPE_CHECKING:
    from ocula.models.qwen3 import Observation

# Modules that only read out actions; the optimizer gives them their own group.
HEAD_MODULES = (
    "action_blocks",
    "locality",
    "action_norm",
    "query_bias",
    "query_relative",
    "visit_embed",
    "patch_deep",
    "patch_position",
    "patch_extent",
    "patch_relative",
    "routing_head",
    "sigma_head",
)


@dataclass
class GazePredictorConfig:
    """Feature and model sizes, the label scale, and the predictor's time scales."""

    feature_dim: int = 2304  # tap features per Reader token
    dim: int = 256
    heads: int = 8
    memory_slots: int = 4
    memory_blocks: int = 1
    action_blocks: int = 1
    routing: int = 7  # teacher-label spreads (routing_target) in units of 1 / routing of the frame
    sigma_init: float = 1.0  # latent coordinate scale at initialization
    sigma_min: float = 0.02
    sigma_max: float = 4.0
    visit_grid: int = 8
    frequencies: int = 8
    time_scale: float = 4.0  # seconds; log-progress reaches 1 here
    visit_half_life: float = 4.0  # seconds
    ffn_mult: int = 2

    def __post_init__(self) -> None:
        if self.routing < 1:
            raise ValueError("routing must be positive")
        if not 0 < self.sigma_min < self.sigma_init < self.sigma_max:
            raise ValueError("need 0 < sigma_min < sigma_init < sigma_max")
        if self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")
        if not isinstance(self.ffn_mult, int) or self.ffn_mult < 1:
            raise ValueError("ffn_mult must be a positive integer")


@dataclass
class PredictorState:
    """The recurrent state carried from one observation to the next."""

    memory: Tensor  # (slots, dim)
    visits: Tensor  # (visit_grid, visit_grid) executed fovea points, decayed with time
    last_action: Tensor  # (4,) fixation x, y, fovea, displacement

    @property
    def fixation(self) -> Tensor:
        return self.last_action[:2]


@dataclass
class PositionDistribution:
    """A decision's distribution over fovea points: per component, its routing probability,
    latent coordinate's mean and log-scale, and support box."""

    cell_log_probs: Tensor  # (cells,)
    mu: Tensor  # (cells, 2)
    log_sigma: Tensor  # (cells, 2)
    lower: Tensor  # (cells, 2) each cell's lower corner, source-normalized
    width: Tensor  # (cells, 2) and its size

    def detach(self) -> PositionDistribution:
        return PositionDistribution(
            *(
                v.detach()
                for v in (self.cell_log_probs, self.mu, self.log_sigma, self.lower, self.width)
            )
        )


@dataclass
class Action:
    """How the next observation is read: as a fovea at `fixation`, or uniformly (`fovea` False, the
    fixation kept). A fovea action without its cell and latent is a point to read at."""

    fixation: Tensor  # (2,)
    cell: int | None = None
    latent: Tensor | None = None  # (2,) the latent coordinate z
    fovea: bool = True


def covering(points: Tensor, centres: Tensor, extents: Tensor) -> Tensor:
    """(points,) for each (x, y) point the index of the patch box containing it, or of the
    nearest box when none does."""
    gap = ((points[:, None] - centres[None]).abs() - extents[None] / 2).clamp_min(0)
    return gap.square().sum(-1).argmin(-1)


class GazePredictor(nn.Module):
    """Absorbs each observation into memory and reads out the next observation's fovea point."""

    def __init__(self, config: GazePredictorConfig) -> None:
        super().__init__()
        self.config = cfg = config
        dim = cfg.dim

        self.token_norm = nn.LayerNorm(cfg.feature_dim)
        self.token_proj = nn.Linear(cfg.feature_dim, dim)
        self.extent_proj = nn.Linear(2, dim)
        self.position = FourierFeatures(dim, cfg.frequencies)
        self.relative = FourierFeatures(dim, cfg.frequencies)
        self.context_proj = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.time_proj = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.history_proj = nn.Sequential(nn.Linear(cfg.visit_grid**2, dim), nn.LayerNorm(dim))

        self.memory_init = nn.Parameter(torch.randn(cfg.memory_slots, dim) * 0.02)
        self.memory_addresses = nn.Parameter(torch.randn(cfg.memory_slots, dim))
        self.fixation_position = FourierFeatures(dim, cfg.frequencies)
        self.memory_blocks = nn.ModuleList(
            MemoryBlock(dim, cfg.heads, ffn_mult=cfg.ffn_mult) for _ in range(cfg.memory_blocks)
        )
        self.memory_gate = nn.Parameter(torch.full((cfg.memory_slots, 1), -2.0))  # sigmoid ~ 0.12
        self.time_gate = nn.Linear(3, cfg.memory_slots)
        self.memory_norm = nn.LayerNorm(dim)

        # The localization branch: every patch of the observation at its true source geometry.
        self.patch_deep = nn.Sequential(
            nn.LayerNorm(cfg.feature_dim), nn.Linear(cfg.feature_dim, dim)
        )
        self.patch_position = FourierFeatures(dim, cfg.frequencies)
        self.patch_extent = nn.Linear(2, dim)
        self.patch_relative = FourierFeatures(dim, cfg.frequencies)

        # One query per cell, starting from its own patch, reads the memory, the observation
        # and its patches.
        self.query_bias = nn.Parameter(torch.zeros(dim))
        self.query_relative = FourierFeatures(dim, cfg.frequencies)
        self.visit_embed = nn.Linear(1, dim)
        self.action_blocks = nn.ModuleList(
            CrossBlock(dim, cfg.heads, ffn_mult=cfg.ffn_mult) for _ in range(cfg.action_blocks)
        )
        # Each head sees tokens and patches through a Gaussian window around its cell's
        # centre, in the cell's size, log-width learned per block and head, starting from
        # half a cell to eight cells across the heads.
        windows = torch.linspace(math.log(0.5), math.log(8.0), cfg.heads)
        self.locality = nn.Parameter(windows.repeat(cfg.action_blocks, 1))
        self.action_norm = nn.LayerNorm(dim)
        self.routing_head = nn.Linear(dim, 3)  # routing logit and the latent residual
        self.sigma_head = nn.Linear(dim, 2)  # the latent log-scale
        for layer in (
            self.extent_proj,
            self.time_proj[-1],
            self.time_gate,
            self.visit_embed,
            self.routing_head,
            self.sigma_head,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        span = math.log(cfg.sigma_max) - math.log(cfg.sigma_min)
        start = (math.log(cfg.sigma_init) - math.log(cfg.sigma_min)) / span
        self._sigma = (math.log(cfg.sigma_min), span, math.log(start / (1 - start)))

    @property
    def device(self) -> torch.device:
        return self.query_bias.device

    def initial_state(self, prior: Tensor) -> PredictorState:
        """The state before the first observation: initial memory, no visits, fixation at
        `prior`."""
        grid = self.config.visit_grid
        return PredictorState(
            self.memory_init,
            torch.zeros(grid, grid, device=self.device),
            torch.cat([prior.float().to(self.device), torch.zeros(2, device=self.device)]),
        )

    def cell_of(self, xy: Sequence[float] | Tensor, distribution: PositionDistribution) -> int:
        """The cell whose box covers `xy`, or the nearest one."""
        lower, width = (
            distribution.lower.detach().double().cpu(),
            distribution.width.detach().double().cpu(),
        )
        point = torch.as_tensor(xy, dtype=torch.float64).cpu()
        return int(covering(point[None], lower + width / 2, width)[0])

    def base(self, fixation: Tensor, inset: Tensor, lower: Tensor, width: Tensor) -> Tensor:
        """(cells, 2) b_c, the latent point of zero residual: the gaze held `inset` inside its
        own cell, its nearest point in another."""
        gaze = fixation.to(self.device).float()
        point = torch.minimum(torch.maximum(gaze, lower), lower + width)
        relative = (point - lower) / width
        return torch.logit(torch.minimum(torch.maximum(relative, inset), 1 - inset))

    def _inset(self, size_hw: tuple[int, int], width: Tensor) -> Tensor:
        """(cells, 2) one source pixel (frame size `size_hw`) in each cell's relative
        coordinates, for cells of sizes `width`."""
        pixel = torch.tensor([1.0 / size_hw[1], 1.0 / size_hw[0]], device=self.device)
        inset = pixel / width
        if (inset >= 0.5).any():
            raise ValueError("a cell is narrower than two source pixels")
        return inset

    def forward(
        self,
        observation: Observation,
        state: PredictorState,
        *,
        dt: float,
        horizon: float,
        elapsed: float,
        readout: bool = True,
    ) -> tuple[dict | None, Tensor, Tensor]:
        """Absorb one observation. Returns the next-action outputs (None without `readout`),
        the new memory and the decayed visits."""
        visits = state.visits * 2.0 ** (-dt / self.config.visit_half_life)
        time = torch.tensor([dt, horizon, elapsed], device=self.device).log1p()

        def observe(memory: Tensor) -> tuple[Tensor, Tensor]:
            return self._observe(observation, memory, state.last_action, visits, time)

        memory, context = self._maybe_checkpoint(observe, state.memory)
        if not readout:
            return None, memory, visits
        fixation = state.fixation.detach()
        boxes = self._boxes(observation)
        lower, width = boxes[:, :2], boxes[:, 2:] - boxes[:, :2]
        centres = (lower + boxes[:, 2:]) / 2
        inset = self._inset(observation.layout.size_hw, width)
        base = self.base(fixation, inset, lower, width)
        patches = self._patch_features(
            cast(Tensor, observation.deep).flatten(0, 1), centres, width.clamp_min(1e-6), fixation
        )
        tokens = observation.xy.to(self.device).float()

        def read_out(m: Tensor, c: Tensor, p: Tensor) -> dict:
            return self._readout(m, c, p, visits, fixation, base, tokens, centres, width)

        out = self._maybe_checkpoint(read_out, memory, context, patches)
        out.update(lower=lower, width=width)
        return out, memory, visits

    def _maybe_checkpoint(self, function: Callable[..., Any], *tensors: Tensor) -> Any:
        """Recompute the activations in backward when gradients are on."""
        if torch.is_grad_enabled():
            return checkpoint(function, *tensors, use_reentrant=False)
        return function(*tensors)

    def _observe(
        self,
        observation: Observation,
        memory: Tensor,
        last_action: Tensor,
        visits: Tensor,
        time: Tensor,
    ) -> tuple[Tensor, Tensor]:
        cfg, device = self.config, self.device
        features = cast(Tensor, observation.features)
        xy = observation.xy.to(device)
        fixation = last_action[:2]
        tokens = self.token_proj(self.token_norm(features.to(device).float()))
        tokens = (
            tokens
            + self.extent_proj(observation.extent.to(device).clamp_min(1e-6).log())
            + self.position(xy)
            + self.relative((xy - fixation).clamp(-1.0, 1.0))
        )
        progress = time[2:] / math.log1p(cfg.time_scale)
        context = self.context_proj(torch.cat([time[1:2], progress, last_action]))
        context = context + self.time_proj(time)
        recalled = self.history_proj(visits.reshape(1, -1))
        evidence = torch.cat([tokens, context[None], recalled])[None]
        addresses = (self.memory_addresses + self.fixation_position(fixation[None]))[None]
        update = memory[None]
        for block in self.memory_blocks:
            update = block(update, evidence, addresses)
        gate = torch.sigmoid(self.memory_gate + self.time_gate(time)[:, None])
        return self.memory_norm(memory + gate * (update[0] - memory)), evidence[0]

    def _boxes(self, observation: Observation) -> Tensor:
        """(patches, 4) each patch's source box x0, y0, x1, y1, normalized to the source."""
        height, width = observation.layout.size_hw
        boxes = torch.from_numpy(np.asarray(observation.layout.patch_boxes(), dtype=np.float32))
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        return (boxes / scale).to(self.device)

    def _patch_features(
        self, deep: Tensor, centres: Tensor, extents: Tensor, fixation: Tensor
    ) -> Tensor:
        """Combine patch content with its source geometry relative to the current gaze."""
        device = self.device
        return (
            self.patch_deep(deep.to(device).float())
            + self.patch_position(centres.to(device))
            + self.patch_extent(extents.to(device).log())
            + self.patch_relative((centres.to(device) - fixation.to(device)).clamp(-1.0, 1.0))
        )

    def _at(self, grids: Tensor, points: Tensor) -> Tensor:
        """(points, channels) source grids (channels, grid, grid) sampled at `points`."""
        return (
            F.grid_sample(
                grids[None],
                (points * 2 - 1).reshape(1, 1, -1, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            .reshape(len(grids), -1)
            .T
        )

    def _windows(
        self, tokens: Tensor, centres: Tensor, others: int, anchors: Tensor, sizes: Tensor
    ) -> Tensor:
        """(blocks, heads, cells, keys) attention biases -(d / s)^2 / 2, d from a cell's
        centre (`anchors`) to a token or patch centre in the cell's `sizes`, s the head's
        window; zero toward the observation's context, history and memory keys (`others` of them,
        between the tokens and the patches)."""

        def distance(xy: Tensor) -> Tensor:
            return (((xy[None] - anchors[:, None]) / sizes[:, None]) ** 2).sum(-1)

        squared = torch.cat(
            [distance(tokens), tokens.new_zeros(len(anchors), others), distance(centres)], dim=1
        )
        return -squared / (2 * (2 * self.locality).exp()[..., None, None])

    def _readout(
        self,
        memory: Tensor,
        context: Tensor,
        patches: Tensor,
        visits: Tensor,
        fixation: Tensor,
        base: Tensor,
        tokens: Tensor,
        centres: Tensor,
        sizes: Tensor,
    ) -> dict:
        relative = (centres - fixation.to(self.device)).clamp(-1.0, 1.0)
        visited = self.visit_embed(self._at(visits[None], centres))
        queries = (self.query_bias + patches + self.query_relative(relative) + visited)[None]
        # Queries attend memory, the observation and its patches, never each other.
        keys = torch.cat([context, memory, patches])[None]
        others = len(context) - len(tokens) + len(memory)
        windows = self._windows(tokens, centres, others, centres, sizes)
        for block, bias in zip(self.action_blocks, windows, strict=True):
            queries = block(queries, keys, bias)
        cells = self.action_norm(queries[0])
        head = self.routing_head(cells)
        return dict(
            routing=head[:, 0], delta=head[:, 1:3], raw_sigma=self.sigma_head(cells), base=base
        )

    def position_distribution(self, out: dict) -> PositionDistribution:
        """The fovea point's distribution."""
        low, span, shift = self._sigma
        log_sigma = low + span * torch.sigmoid(out["raw_sigma"] + shift)
        return PositionDistribution(
            F.log_softmax(out["routing"], dim=-1),
            out["base"] + out["delta"],
            log_sigma,
            out["lower"],
            out["width"],
        )

    def log_prob(self, distribution: PositionDistribution, action: Action) -> Tensor:
        """The joint log-density of a fovea action's cell and of its point lower_c + width_c *
        sigmoid(latent) in source-normalized coordinates: the cell's probability, the Normal
        log-density of the latent, and the log-Jacobian of the sigmoid and the cell width."""
        cell, latent = cast(int, action.cell), cast(Tensor, action.latent)
        mu, log_sigma = distribution.mu[cell], distribution.log_sigma[cell]
        z = latent.to(mu)
        normal = -0.5 * ((z - mu) / log_sigma.exp()) ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
        jacobian = distribution.width[cell].to(mu).log() + F.logsigmoid(z) + F.logsigmoid(-z)
        return distribution.cell_log_probs[cell] + (normal - jacobian).sum(dim=-1)

    def action_at(self, xy: Sequence[float] | Tensor, distribution: PositionDistribution) -> Action:
        """The fovea action that reads at `xy` (clamped to the frame): the cell of
        `distribution` containing it and its latent. A point on a cell boundary is held 1e-6
        of the cell inside it."""
        point = torch.as_tensor(xy, dtype=torch.float64).detach().cpu().clamp(0.0, 1.0)
        cell = self.cell_of(point, distribution)
        lower = distribution.lower[cell].detach().double().cpu()
        width = distribution.width[cell].detach().double().cpu()
        inside = ((point - lower) / width).clamp(1e-6, 1 - 1e-6)
        return Action(point.float(), cell, torch.logit(inside).float())

    @torch.no_grad()
    def decide(
        self, out: dict, state: PredictorState, *, target: Sequence[float] | Tensor | None = None
    ) -> Action:
        """The next fovea point: the most probable cell at its median point, or a given `target`
        point executed in this decision's cell containing it."""
        distribution = self.position_distribution(out).detach()
        if target is not None:
            return self.action_at(target, distribution)
        log_p = distribution.cell_log_probs.double().cpu()
        lower, width = distribution.lower.double().cpu(), distribution.width.double().cpu()
        cell = int(log_p.argmax())
        mu = distribution.mu[cell].double().cpu()
        return Action((lower[cell] + width[cell] * torch.sigmoid(mu)).float(), cell, mu.float())

    def advance(
        self, state: PredictorState, action: Action, memory: Tensor, visits: Tensor
    ) -> PredictorState:
        """The state after `action`: its fixation, read flag and displacement, plus a visit for a
        fovea read."""
        v = self.config.visit_grid
        fixation = action.fixation.to(memory.device).float()
        ix, iy = (min(v - 1, max(0, math.floor(float(c) * v))) for c in fixation)
        visits = visits.clone()
        if action.fovea:
            visits[iy, ix] += 1.0
        moved = (fixation - state.fixation).norm().reshape(1)
        fovea = torch.tensor([float(action.fovea)], device=moved.device)
        return PredictorState(memory, visits, torch.cat([fixation, fovea, moved]))
