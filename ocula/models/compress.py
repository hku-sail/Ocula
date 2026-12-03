"""Encode-then-compress reads: a uniform read encodes a nested, denser grid, then one map reduces its
Reader tokens (the merger output and every DeepStack stream alike) before the language model.

A compressed observation keeps the Reader's contract: its layout gives each kept token's source centre
and the grid whose units place it (EmbeddedReader.prefix), so selected tokens keep their encoded
positions and pooled tokens sit at their groups' centres on the encoded grid.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ocula.models.geometry import Layout, token_grid
from ocula.models.qwen3 import Observation

COMPRESS_VERSION = "reader_token_compression_v1"
GROUPINGS = ("pool", "medoid")  # one token per k x k group of the encoded grid
SELECTIONS = ("rand", "evs", "divprune")  # a percentage of the encoded tokens
_SPEC = re.compile(rf"x(\d+)(?:\.({'|'.join(GROUPINGS + SELECTIONS)})(\d+(?:\.\d+)?))?")


@dataclass(frozen=True)
class Compression:
    """`xF[.METHOD ARG]`: read F times denser per side, then pool/pick one token per ARG x ARG group
    (pool, medoid), keep ARG percent of each observation's tokens (rand, divprune) or ARG percent
    of the clip's tokens, the first observation whole (evs)."""

    factor: int
    method: str | None = None
    arg: float | None = None

    @classmethod
    def parse(cls, text: str) -> Compression:
        match = _SPEC.fullmatch(text)
        if match is None:
            raise ValueError(f"a compression is xF[.METHOD ARG], got {text!r}")
        factor, method = int(match[1]), match[2]
        arg = None if match[3] is None else float(match[3])
        if factor < 1:
            raise ValueError("the grid factor must be positive")
        if method in GROUPINGS:
            if arg is None or arg != int(arg) or arg < 2 or factor % int(arg):
                raise ValueError(
                    "a group side is an integer of at least 2 dividing the grid factor"
                )
            arg = int(arg)
        elif arg is not None and arg == int(arg):
            arg = int(arg)
        if method in SELECTIONS and (arg is None or not 0 < arg <= 100):
            raise ValueError("a kept share is a percentage in (0, 100]")
        return cls(factor, method, arg)

    def __str__(self) -> str:
        return f"x{self.factor}" + ("" if self.method is None else f".{self.method}{self.arg:g}")


def encoded_layout(size_hw: tuple[int, int], pixels: int, factor: int) -> Layout:
    """The uniform lattice `factor` times denser per side than a native read at `pixels`."""
    height, width = size_hw
    rows, cols = token_grid((height, width), pixels)
    rows, cols = factor * rows, factor * cols
    return Layout(
        (height, width),
        (rows, cols),
        (0.5, 0.5),
        False,
        np.linspace(0.0, width, 2 * cols + 1),
        np.linspace(0.0, height, 2 * rows + 1),
    )


@dataclass(frozen=True, eq=False)
class ReducedLayout:
    """A compressed observation as the Reader sees it: token centres and extents (source-normalized)
    and the encoded grid whose units place them."""

    size_hw: tuple[int, int]
    grid: tuple[int, int]
    gaze: tuple[float, float]
    fovea: bool
    centres: np.ndarray
    extents: np.ndarray

    @property
    def tokens(self) -> int:
        return len(self.centres)

    def token_centres(self) -> np.ndarray:
        return self.centres

    def token_extents(self) -> np.ndarray:
        return self.extents


def _rows(value: Tensor | None, index: Tensor) -> Tensor | None:
    return None if value is None else value[index.to(value.device)]


def select(observation: Observation, index: Tensor) -> Observation:
    """The observation's tokens at `index` (sorted), at their encoded positions."""
    embeds, deepstack = cast(Tensor, observation.embeds), cast(tuple, observation.deepstack)
    layout = observation.layout
    index = index.sort().values.cpu()
    keep = index.numpy()
    return replace(
        observation,
        features=_rows(observation.features, index),
        deep=_rows(observation.deep, index),
        xy=observation.xy[index],
        extent=observation.extent[index],
        layout=ReducedLayout(
            layout.size_hw,
            layout.grid,
            layout.gaze,
            layout.fovea,
            layout.token_centres()[keep],
            layout.token_extents()[keep],
        ),
        embeds=embeds[index.to(embeds.device)],
        deepstack=tuple(d[index.to(d.device)] for d in deepstack),
    )


def groups(grid: tuple[int, int], side: int) -> Tensor:
    """(groups, side * side) token indices of each side x side block, both row-major."""
    rows, cols = grid
    index = torch.arange(rows * cols).reshape(rows // side, side, cols // side, side)
    return index.permute(0, 2, 1, 3).reshape(-1, side * side)


def _mean(value: Tensor, members: Tensor) -> Tensor:
    return value[members.to(value.device)].float().mean(1).to(value.dtype)


def pool(observation: Observation, side: int) -> Observation:
    """Each side x side group's mean token at the group's centre; the predictor features go."""
    embeds, deepstack = cast(Tensor, observation.embeds), cast(tuple, observation.deepstack)
    layout = observation.layout
    members = groups(layout.grid, side).numpy()
    centres, extents = layout.token_centres(), layout.token_extents()
    middle = centres[members].mean(1)
    size = (centres + extents / 2)[members].max(1) - (centres - extents / 2)[members].min(1)
    index = torch.from_numpy(members)
    return replace(
        observation,
        features=None,
        deep=None,
        xy=torch.from_numpy(middle).float(),
        extent=torch.from_numpy(size).float(),
        layout=ReducedLayout(layout.size_hw, layout.grid, layout.gaze, layout.fovea, middle, size),
        embeds=_mean(embeds, index),
        deepstack=tuple(_mean(d, index) for d in deepstack),
    )


def medoid(observation: Observation, side: int) -> Observation:
    """Each group's real token closest (cosine, merger output) to the group's mean."""
    embeds = cast(Tensor, observation.embeds)
    members = groups(observation.layout.grid, side)
    tokens = embeds.float()[members.to(embeds.device)]
    mean = tokens.mean(1, keepdim=True)
    best = F.cosine_similarity(tokens, mean, dim=-1).argmax(1).cpu()
    return select(observation, members[torch.arange(len(members)), best])


def seeded_sample(count: int, keep: int, key: Sequence, number: int) -> Tensor:
    """`keep` of `count` indices, fixed by the video and its source frame."""
    identity = json.dumps([COMPRESS_VERSION, "rand", list(key), int(number)], separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") >> 1
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(count, generator=generator)[:keep]


def evs_keep(frames: Tensor, share: float) -> tuple[list[Tensor], bool]:
    """Embedding-space EVS (Bagrov et al. 2025, sec. 3.2) under the clip's budget: the first
    observation whole, then the tokens that changed most (cosine, same grid cell, previous
    observation) across the clip until `share` of its tokens; False when the anchor alone exceeds
    the budget."""
    count, tpf, _ = frames.shape
    target = round(share * count * tpf)
    keep = [torch.arange(tpf)]
    if count == 1:
        return keep, target >= tpf
    unit = F.normalize(frames.float(), dim=-1)
    change = (1 - (unit[1:] * unit[:-1]).sum(-1)).flatten().cpu()
    chosen = torch.zeros_like(change, dtype=torch.bool)
    chosen[torch.argsort(change, descending=True, stable=True)[: max(0, target - tpf)]] = True
    keep += [row.nonzero().flatten() for row in chosen.view(count - 1, tpf)]
    return keep, target >= tpf


# DivPrune, per observation, post-merger and question-blind. The author layer-0 selector
# (github.com/vbdi/divprune at 799e2d9, LLaVA/llava/model/llava_arch.py) uses projected visual
# features and greedy max-min cosine diversity. We operate on each observation (native pair)
# independently, using post-merger features. This is an adaptation, not the original video path.
# Unique-index masking and epsilon normalization explicitly handle degeneracy.
DIVPRUNE_VERSION = "divprune_qwen3_per_observation_v1"


def divprune_indices(features: Tensor, keep: int) -> Tensor:
    """Exactly K unique indices in original order; float32 scores, first-index ties.

    Initialize by largest nearest-neighbor distance (author second-smallest
    distance per column); then maximize minimum distance to selected tokens.
    Zero vectors normalize to zero and have cosine distance one to every vector.
    """
    count = len(features)
    if keep == count:
        return torch.arange(count, dtype=torch.long, device=features.device)
    unit = F.normalize(features.float(), p=2, dim=1, eps=1e-12)
    distances = 1.0 - unit @ unit.T
    scores = torch.topk(distances, k=2, dim=0, largest=False).values[1]
    chosen = torch.empty(keep, dtype=torch.long, device=features.device)
    selected = torch.zeros(count, dtype=torch.bool, device=features.device)
    closest = None
    for step in range(keep):
        index = torch.argmax(scores.masked_fill(selected, -torch.inf))
        chosen[step] = index
        selected[index] = True
        closest = distances[index] if closest is None else torch.minimum(closest, distances[index])
        scores = closest
    return chosen.sort().values


def compress(
    observations: Sequence[Observation],
    spec: Compression,
    *,
    key: Sequence = (),
    numbers: Sequence[int] = (),
) -> tuple[list[Observation], dict]:
    """The Reader's observations of one clip and the receipt of what the tower and the Reader
    saw."""
    receipt = dict(
        version=COMPRESS_VERSION,
        spec=str(spec),
        encoded_grids=[list(o.layout.grid) for o in observations],
        encoded_tokens=[o.tokens for o in observations],
    )
    method, arg = spec.method, spec.arg
    if method is None:
        out = list(observations)
    elif method == "pool":
        out = [pool(o, arg) for o in observations]
        receipt["positions"] = "group_centre_encoded_grid"
    elif method == "medoid":
        out = [medoid(o, arg) for o in observations]
    elif method == "rand":
        out = [
            select(o, seeded_sample(o.tokens, max(1, round(arg / 100 * o.tokens)), key, n))
            for o, n in zip(observations, numbers, strict=True)
        ]
    elif method == "divprune":
        # A native pair is one observation; one map covers the merger, every DeepStack stream and
        # the positions.
        budgets = [max(1, round(o.tokens * arg / 100)) for o in observations]
        out = [
            select(o, divprune_indices(cast(Tensor, o.embeds), k))
            for o, k in zip(observations, budgets, strict=True)
        ]
        receipt.update(version=DIVPRUNE_VERSION, requested_reader_tokens=budgets)
    else:
        frames = torch.stack([o.embeds for o in observations])  # type: ignore[misc]
        keep, feasible = evs_keep(frames, arg / 100)
        receipt["anchor_within_budget"] = feasible
        out = [select(o, k) for o, k in zip(observations, keep, strict=True)]
    receipt["reader_tokens"] = [o.tokens for o in out]
    receipt["vit_patches"] = 4 * sum(receipt["encoded_tokens"])
    return out, receipt
