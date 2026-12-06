"""The Predictor's losses on teacher labels: one teacher-forced native-pair episode and its two
objectives.

Frames 2k and 2k + 1 of a window form observation k, read at one shared gaze (tower.py) and
available at frame 2k + 1's time (data/pairs.py); the decision after it is fitted to the teacher's
point for frame 2k + 2, which the teacher chose seeing frames up to 2k + 1. The history is the
student's own: each labelled decision executes the teacher's point with probability
`teacher_forcing`, else the student's own decision, greedy or ranked IOR (pair_episode).

A labelled point's loss (c1_terms; pair_episode) is the routing cross-entropy toward
its routing target plus a coordinate weight times the negative log-density of the point within its
cell, Jacobian included. The target is an isotropic Gaussian of `sigma` times 1 / routing of the
frame around the point, as its mass in each patch box of the decision (`gaussian`), or the point's
own box (`cell`).

With `candidates` (ranked_set), each labelled decision is fitted to its ranked candidate set and a
forced decision executes a candidate drawn by rank. Coordinates are source-normalized. Candidate
importance supplies only ordinal/tie information, never a calibrated reward or confidence. The
ranked objective gives all distinct candidate points explicit routing mass. Its coordinate loss
accepts any labelled point in a cell; it does not fit their average as an artificial target.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.special import ndtr

from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.models.predictor import GazePredictor, PositionDistribution
from ocula.rollout import AcquisitionLoop

ROUTING_TARGETS = ("gaussian", "cell")


def routing_target(
    predictor: GazePredictor,
    point: tuple[float, float],
    sigma: float,
    distribution: PositionDistribution,
    kind: str = "gaussian",
) -> Tensor:
    """(cells,) the routing target of a point: the mass in each cell's box of an isotropic
    Gaussian of `sigma` / routing around it (separable differences of the normal CDF), or with
    `cell` the point's own box (the deployed most-probable-cell decoder's target)."""
    if kind not in ROUTING_TARGETS:
        raise ValueError(f"kind must be one of {ROUTING_TARGETS}")
    x, y = point
    if kind == "cell":
        target = torch.zeros(len(distribution.cell_log_probs), dtype=torch.float64)
        target[predictor.cell_of((x, y), distribution)] += 1.0
        return target.float()
    lower, size = (
        distribution.lower.detach().double().cpu(),
        distribution.width.detach().double().cpu(),
    )
    spread = sigma * (1.0 / predictor.config.routing)
    centre = torch.tensor((x, y), dtype=torch.float64)
    low, high = (lower - centre) / spread, (lower + size - centre) / spread
    weight = (ndtr(high) - ndtr(low)).prod(-1)
    return (weight / weight.sum()).float()


def c1_terms(
    predictor: GazePredictor,
    distribution: PositionDistribution,
    point: tuple[float, float],
    *,
    sigma: float,
    routing: str,
) -> tuple[Tensor, Tensor]:
    """(routing cross-entropy, coordinate NLL) of a labelled point: the cross-entropy of the
    decision's cells toward the point's routing target, and the negative log-density of the point
    within its cell."""
    weights = routing_target(predictor, point, sigma, distribution, routing)
    routing_ce = -(weights.to(distribution.mu.device) * distribution.cell_log_probs).sum()
    action = predictor.action_at(point, distribution)
    nll = -(predictor.log_prob(distribution, action) - distribution.cell_log_probs[action.cell])
    return routing_ce, nll


def ranked_candidates(
    candidates: Sequence[tuple[float, ...]],
) -> tuple[tuple[tuple[float, ...], ...], Tensor]:
    """Canonical distinct points and a declared, tie-aware reciprocal-rank prior.

    Importance determines order and ties only. Exact duplicate points keep their
    highest importance before ranks are assigned. Changing is deliberately unused:
    a nonchanging label does not establish that a student has exhausted a region.
    """
    by_point = {}
    for candidate in candidates:
        point = tuple(candidate[:2])
        if point not in by_point or candidate[2] > by_point[point][2]:
            by_point[point] = tuple(candidate)
    values = tuple(sorted(by_point.values(), key=lambda c: (-c[2], c[0], c[1])))
    weights = torch.empty(len(values), dtype=torch.float64)
    first = 0
    while first < len(values):
        last = first + 1
        while last < len(values) and values[last][2] == values[first][2]:
            last += 1
        gain = sum(1 / (index + 1) for index in range(first, last)) / (last - first)
        weights[first:last] = gain
        first = last
    return values, weights / weights.sum()


def ranked_supervision(
    predictor: GazePredictor,
    distribution: PositionDistribution,
    candidates: Sequence[tuple[float, ...]],
) -> tuple[Tensor, Tensor, dict]:
    """Full-cell CE plus a per-cell acceptable latent-point set likelihood.

    Routing mass is the sum of the declared candidate weights in each covering
    cell, matching the deployed cell decoder. Within a cell, -log sum_i q_i p(z_i)
    permits a labelled mode instead of requiring the mean of different points.
    Latent Normal densities avoid a source-coordinate Jacobian favoring points
    near a cell boundary. For one point, gradients match c1_terms' coordinate NLL;
    values differ by its label-only log-Jacobian. This is not a source density or
    a multimodal head: every cell still predicts one sigmoid-Normal.
    """
    values, weights = ranked_candidates(candidates)
    actions = [predictor.action_at(candidate[:2], distribution) for candidate in values]
    by_cell = {}
    for index, action in enumerate(actions):
        by_cell.setdefault(action.cell, []).append(index)

    cells = [action.cell for action in actions]
    latent = torch.stack([action.latent for action in actions]).to(distribution.mu)
    mu, log_sigma = distribution.mu[cells], distribution.log_sigma[cells]
    log_density = (
        -0.5 * ((latent - mu) / log_sigma.exp()).square() - log_sigma - 0.5 * math.log(2 * math.pi)
    ).sum(-1)

    target = torch.zeros_like(distribution.cell_log_probs)
    coordinate = distribution.mu.sum() * 0.0
    for cell, indices in by_cell.items():
        mass = float(weights[indices].sum())
        target[cell] = mass
        log_weights = (weights[indices] / mass).log().to(log_density)
        coordinate = coordinate - mass * torch.logsumexp(log_weights + log_density[indices], dim=0)
    routing = -(target * distribution.cell_log_probs).sum()
    first_point = tuple(candidates[0][:2])
    c1_index = next(i for i, value in enumerate(values) if tuple(value[:2]) == first_point)
    stats = dict(
        candidate_total=len(candidates),
        candidate_unique=len(values),
        candidate_duplicate_points=len(candidates) - len(values),
        candidate_target_cells=len(by_cell),
        candidate_cell_collisions=len(values) - len(by_cell),
        candidate_c1_mass=float(weights[c1_index]),
        candidate_entropy=float(-(weights * weights.log()).sum()),
    )
    return routing, coordinate, stats


def load_candidates(path: Path | str, entries: Sequence[dict]) -> dict[tuple, dict[int, tuple]]:
    """Each entry's ranked candidates (x, y, importance, changing) by decision frame, from the JSONL
    at `path`, which scripts/data/build_predictor_split.py checked against the labels."""
    selected = {tuple(e["video"]) for e in entries}
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    return {
        tuple(row["video"]): {
            int(number): tuple(tuple(float(x) for x in c) for c in values)
            for number, values in row["frames"].items()
        }
        for row in rows
        if tuple(row["video"]) in selected
    }


def mirror_candidates(decisions: dict[int, tuple]) -> dict[int, tuple]:
    """The candidates mirrored left-right (x to 1 - x)."""
    return {
        n: tuple((1 - x, y, importance, changing) for x, y, importance, changing in values)
        for n, values in decisions.items()
    }


def pair_episode(
    loop: AcquisitionLoop,
    clip: Clip,
    labels: dict[int, GazeLabel],
    *,
    teacher_forcing: float,
    generator: torch.Generator,
    sigma: float = 0.25,
    coordinate_weight: float = 1.0,
    routing: str = "gaussian",
    candidates: dict | None = None,
    rollout_mode: str = "greedy",
) -> tuple[torch.Tensor, dict]:
    """The mean loss of the labelled decisions along one executed history of a paired clip."""
    predictor = loop.predictor
    state = loop.initial_state()
    fixation, fovea = torch.tensor(loop.prior), loop.initial_fovea
    terms, forced, decisions, tokens = [], 0, 0, 0
    decoder = loop.initial_decoder(rollout_mode)
    auxiliary = []
    routing_terms, coordinate_terms = [], []
    movement, free_distance, free_c1_distance = [], [], []
    for k, (frame, _) in enumerate(zip(clip.frames, clip.stamps, strict=True)):
        observation = loop.encoder.encode(frame, fixation, fovea)
        tokens += observation.tokens
        out, memory, visits = loop.absorb(observation, state, clip.stamps, k)
        if k == len(clip.frames) - 1:
            break
        label = labels.get(clip.numbers[k + 1])
        target = None
        draw = float(torch.rand((), generator=generator))  # one draw per decision, labelled or not
        if label is not None and label.has_gaze:
            point = (label.x, label.y)
            distribution = predictor.position_distribution(out)
            if candidates is not None:
                values = candidates[clip.numbers[k + 1]]
                routing_ce, nll, stats = ranked_supervision(predictor, distribution, values)
                auxiliary.append(stats)
            else:
                routing_ce, nll = c1_terms(
                    predictor, distribution, point, sigma=sigma, routing=routing
                )
            routing_terms.append(float(routing_ce.detach()))
            coordinate_terms.append(float(nll.detach()))
            terms.append(routing_ce + coordinate_weight * nll)
            if draw < teacher_forcing:
                if candidates is not None:
                    choices, probabilities = ranked_candidates(values)
                    selected = int(torch.multinomial(probabilities, 1, generator=generator))
                    target = choices[selected][:2]
                else:
                    target = point
                forced += 1
        if decoder is None:
            action = predictor.decide(out, state, target=target)
        else:
            action, _ = decoder.decide(predictor, out, state, target=target)
        realized = action.fixation.detach().cpu()
        movement.append(float((realized - fixation).norm()))
        if target is None and label is not None and label.has_gaze:
            free_c1_distance.append(float((realized - torch.tensor([label.x, label.y])).norm()))
            points = (
                [value[:2] for value in candidates[clip.numbers[k + 1]]]
                if candidates is not None
                else [[label.x, label.y]]
            )
            free_distance.append(float((torch.tensor(points) - realized).norm(dim=-1).min()))
        state = predictor.advance(state, action, memory, visits)
        fixation, fovea = action.fixation.cpu(), action.fovea
        decisions += 1
    loss = torch.stack(terms).mean()
    metrics = dict(
        loss=float(loss.detach()),
        position_labelled=len(terms),
        frames=len(clip.frames),
        tokens_per_frame=tokens / len(clip.frames),
        forced=forced,
        decisions=decisions,
        teacher_forcing_probability=teacher_forcing,
        mean_action_distance=sum(movement) / len(movement),
        near_stay_fraction=sum(value < 0.02 for value in movement) / len(movement),
        free_decisions=len(free_distance),
        free_candidate_distance=sum(free_distance) / len(free_distance) if free_distance else 0.0,
        free_c1_distance=sum(free_c1_distance) / len(free_c1_distance) if free_c1_distance else 0.0,
    )
    if candidates is not None:
        metrics["routing_ce"] = sum(routing_terms) / len(routing_terms)
        metrics["coordinate_latent_set_nll"] = sum(coordinate_terms) / len(coordinate_terms)
    else:
        metrics["c1_routing_ce"] = sum(routing_terms) / len(routing_terms)
        metrics["c1_coordinate_nll"] = sum(coordinate_terms) / len(coordinate_terms)
    if decoder is not None:
        metrics["ior_switches"] = decoder.switches
    if auxiliary:
        for name in auxiliary[0]:
            metrics[name] = sum(row[name] for row in auxiliary) / len(auxiliary)
    return loss, metrics
