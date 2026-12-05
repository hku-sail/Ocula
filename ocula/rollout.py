"""The closed gaze acquisition loop. Evaluation and export run it whole
(AcquisitionLoop.rollout); Predictor training (predictor_loss.pair_episode) runs its
step (AcquisitionLoop.absorb) with teacher forcing.

    observation t:  O_t = encode(I_t, gaze_t)          # gaze_t was chosen after observation t - 1
                    out_t, m_t = predictor(O_t, m_{t-1})
                    gaze_{t+1} = decide(out_t)

The initial read is part of the Predictor's contract: uniform reads the first observation
uniformly at the prior; centre_warp warps it at the centre.
Each rollout resets memory and executed-gaze history. Questions never enter it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import cast

import torch
from torch import Tensor, nn

from ocula.models.predictor import Action, GazePredictor, PositionDistribution, PredictorState
from ocula.models.qwen3 import FoveatedEncoder, Observation

RESET_VERSION = "centre_warp_reset_v1"
IOR_VERSION = "ranked_ior_local_dwell_v1"
DECODE_MODES = ("greedy", "ranked_ior")  # the most probable cell, or the ranked IOR decoder
INITIAL_READS = ("uniform", "centre_warp")  # how each episode's first observation is read


@dataclass
class Step:
    """One observation of a rollout: where and how it was read, and the decision taken after it."""

    time: float
    fixation: tuple[float, float]  # where this observation was read
    fovea: bool  # how it was read
    tokens: int
    action: Action | None = None  # the decision after this observation; None at the last


@dataclass
class Trajectory:
    """A rollout: every observation and step, and each decision's distribution."""

    observations: list[Observation]
    steps: list[Step]
    distributions: list[PositionDistribution]  # one per decision

    @property
    def actions(self) -> list[Action]:
        """The decision taken after each observation but the last."""
        return [cast(Action, step.action) for step in self.steps[:-1]]

    @property
    def encoder_calls(self) -> int:
        """Tower passes made by the rollout: one per observation."""
        return len(self.observations)


class RankedIOR:
    """Deterministic local dwell breaker, with executed-history-only state.

    This never permanently masks an episode's previously seen places. A forced target
    always wins. A switch clears the dwell history.
    """

    def __init__(self, dwell: int = 3, radius: float = 0.1) -> None:
        self.dwell, self.radius = dwell, radius
        self.history: list[Tensor] = []
        self.switches = 0

    def observe(self, fixation: Tensor) -> None:
        """Record a realized foveated read, including the initial centre-warp read."""
        self.history.append(fixation.detach().float().cpu().clone())
        self.history = self.history[-self.dwell :]

    @torch.no_grad()
    def decide(
        self,
        predictor: GazePredictor,
        out: dict,
        state: PredictorState,
        *,
        target: Sequence[float] | Tensor | None = None,
    ) -> tuple[Action, bool]:
        """(action, switched): the greedy decision or, when the last `dwell` reads all lie
        within `radius` of it, the most probable cell whose centre and median both leave that
        region. A forced `target` always wins; the executed point joins the history."""
        action = predictor.decide(out, state, target=target)
        switched = False
        if target is None and len(self.history) >= self.dwell:
            recent = torch.stack(self.history[-self.dwell :]).double()
            greedy = action.fixation.detach().double().cpu()
            if bool(((recent - greedy).norm(dim=-1) <= self.radius).all()):
                distribution = predictor.position_distribution(out).detach()
                lower, width = distribution.lower.double().cpu(), distribution.width.double().cpu()
                centres = lower + width / 2
                median = lower + width * distribution.mu.double().cpu().sigmoid()
                support = (centres - greedy).norm(dim=-1) <= self.radius
                support[action.cell] = True
                eligible = ~support
                eligible &= ((centres[:, None] - recent).norm(dim=-1) > self.radius).all(-1)
                # A large cell's latent median may still hug the old gaze; require the
                # executed point, not merely its centre, to leave the dwell region.
                eligible &= ((median[:, None] - recent).norm(dim=-1) > self.radius).all(-1)
                if bool(eligible.any()):
                    cell = int(
                        distribution.cell_log_probs.double()
                        .cpu()
                        .masked_fill(~eligible, -math.inf)
                        .argmax()
                    )
                    action = Action(median[cell].float(), cell, distribution.mu[cell].float().cpu())
                    self.history.clear()
                    self.switches += 1
                    switched = True
        self.observe(action.fixation)
        return action, switched


class AcquisitionLoop(nn.Module):
    """A recurrent gaze predictor closing the acquisition loop through a foveated encoder."""

    def __init__(
        self,
        predictor: GazePredictor,
        encoder: FoveatedEncoder,
        *,
        nominal_dt: float,
        prior: tuple[float, float] = (0.5, 0.5),
        decode_mode: str = "greedy",
        ior_dwell: int = 3,
        ior_radius: float = 0.1,
        initial_read: str = "uniform",
    ) -> None:
        super().__init__()
        if decode_mode not in DECODE_MODES:
            raise ValueError(f"decode_mode must be one of {DECODE_MODES}, got {decode_mode!r}")
        if initial_read not in INITIAL_READS:
            raise ValueError(f"initial_read must be one of {INITIAL_READS}, got {initial_read!r}")
        self.predictor, self.encoder = predictor, encoder
        x, y = prior
        self.prior = (float(x), float(y))
        self.nominal_dt = float(nominal_dt)
        self.decode_mode, self.ior_dwell, self.ior_radius = decode_mode, ior_dwell, ior_radius
        self.initial_read = initial_read

    def contract(self) -> dict:
        """What a checkpoint needs to run as trained."""
        record = dict(
            prior=list(self.prior),
            nominal_dt=self.nominal_dt,
            predictor=asdict(self.predictor.config),
            encoder=self.encoder.identity(),
        )
        if self.decode_mode != "greedy":
            record["training_decoder"] = dict(
                mode=self.decode_mode,
                version=IOR_VERSION,
                dwell=self.ior_dwell,
                radius=self.ior_radius,
            )
        if self.initial_fovea:
            record.update(initial_read=self.initial_read, reset_version=RESET_VERSION)
        return record

    @property
    def initial_fovea(self) -> bool:
        """Whether each episode's first observation is a centre warp rather than uniform."""
        return self.initial_read == "centre_warp"

    def initial_state(self) -> PredictorState:
        """The predictor state before the first observation; a centre-warp start records it as a
        foveated, visited read."""
        state = self.predictor.initial_state(torch.tensor(self.prior))
        if self.initial_fovea:
            state.last_action[2] = 1.0
            grid = self.predictor.config.visit_grid
            x, y = (min(grid - 1, int(v * grid)) for v in self.prior)
            state.visits[y, x] = 1.0
        return state

    def absorb(
        self, observation: Observation, state: PredictorState, stamps: Sequence[float], t: int
    ) -> tuple[dict | None, Tensor, Tensor]:
        """The predictor's step on observation `t` of a clip stamped `stamps`: it is told the
        interval it has just observed (the planned tick at the first), and reads out the next
        decision unless `t` is the last."""
        dt = stamps[t] - stamps[t - 1] if t else 0.0
        return self.predictor(
            observation,
            state,
            dt=dt,
            horizon=dt if t else self.nominal_dt,
            elapsed=stamps[t] - stamps[0],
            readout=t < len(stamps) - 1,
        )

    def initial_decoder(self, mode: str) -> RankedIOR | None:
        """The decoder an episode in `mode` starts with: None for greedy, or a fresh RankedIOR
        that has already seen a centre-warp first read."""
        if mode not in DECODE_MODES:
            raise ValueError(f"mode must be one of {DECODE_MODES}, got {mode!r}")
        if mode != "ranked_ior":
            return None
        decoder = RankedIOR(self.ior_dwell, self.ior_radius)
        if self.initial_fovea:
            decoder.observe(torch.tensor(self.prior))
        return decoder

    def rollout(
        self, frames: list[Tensor], stamps: list[float], *, mode: str = "greedy"
    ) -> Trajectory:
        """Run the loop over one clip, deciding by `mode`: the most probable cell at its median
        point, or `ranked_ior`."""
        count = len(frames)
        predictor = self.predictor
        state = self.initial_state()
        fixation, read_fovea = torch.tensor(self.prior), self.initial_fovea
        steps, seen, distributions = [], [], []
        decoder = self.initial_decoder(mode)
        for t in range(count):
            observation = self.encoder.encode(frames[t], fixation, read_fovea)
            out, memory, visits = self.absorb(observation, state, stamps, t)
            step = Step(float(stamps[t]), tuple(fixation.tolist()), read_fovea, observation.tokens)
            seen.append(observation)
            steps.append(step)
            if t == count - 1:
                break
            if decoder is not None:
                action, _ = decoder.decide(predictor, out, state)
            else:
                action = predictor.decide(out, state)
            step.action = action
            distributions.append(predictor.position_distribution(out))
            state = predictor.advance(state, action, memory, visits)
            fixation, read_fovea = action.fixation.cpu(), action.fovea
        return Trajectory(seen, steps, distributions)
