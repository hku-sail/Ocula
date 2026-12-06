"""The Predictor's frozen DEV: parent-held-out clips scored along fully autonomous histories."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from ocula.data.acquisition import load_acquisition_manifest
from ocula.data.labels import load_labels
from ocula.training.predictor_loss import load_candidates, pair_episode
from ocula.utils import capture_rng, gather, restore_rng, seeded

if TYPE_CHECKING:
    from ocula.rollout import AcquisitionLoop
    from ocula.training.predictor import PredictorConfig

VERSION = "predictor_parent_dev_v1"
EPISODE_FRAMES = 16


@dataclass
class PredictorDev:
    entries: list[dict]
    labels: dict
    candidates: dict
    identity: dict


def load_predictor_dev(config: PredictorConfig) -> PredictorDev | None:
    """The frozen DEV set the configuration names, or None."""
    if config.dev_manifest is None:
        return None
    manifest = load_acquisition_manifest(config.dev_manifest)
    entries = manifest["fit"]
    labels = load_labels(config.dev_labels)
    candidates = load_candidates(config.dev_candidates, entries)
    identity = dict(version=VERSION, manifest=manifest["manifest_sha256"])
    return PredictorDev(entries, labels, candidates, identity)


def _mean_metrics(metrics: list[dict]) -> dict:
    return {
        name: sum(float(row[name]) for row in metrics) / len(metrics) for name in sorted(metrics[0])
    }


def summarize_dev(rows: list[dict], entries: list[dict]) -> dict:
    """Average entries within parents, parents within sources, then sources equally."""
    expected = {tuple(entry["video"]): entry for entry in entries}
    if len(rows) != len(expected) or {tuple(row["video"]) for row in rows} != set(expected):
        raise ValueError("predictor DEV evaluation roster is incomplete or duplicated")
    grouped = {}
    for row in rows:
        grouped.setdefault((row["source"], row["parent"]), []).append(row)
    parents = [
        dict(
            source=source,
            parent=parent,
            videos=len(group),
            metrics=_mean_metrics([row["metrics"] for row in group]),
        )
        for (source, parent), group in sorted(grouped.items())
    ]
    by_source = {}
    for source in sorted({row["source"] for row in parents}):
        selected = [row for row in parents if row["source"] == source]
        by_source[source] = dict(
            parents=len(selected),
            videos=sum(row["videos"] for row in selected),
            metrics=_mean_metrics([row["metrics"] for row in selected]),
        )
    return dict(
        videos=len(rows),
        parents=parents,
        by_source=by_source,
        macro=_mean_metrics([row["metrics"] for row in by_source.values()]),
        episodes=sorted(rows, key=lambda row: tuple(row["video"])),
    )


@torch.no_grad()
def evaluate_predictor_dev(
    loop: AcquisitionLoop,
    config: PredictorConfig,
    dev: PredictorDev,
    *,
    step: int,
    rank: int,
    world: int,
) -> dict:
    """A deterministic visit-0 window per entry, without changing training state or RNG."""
    from ocula.training.predictor import load_window

    device = loop.predictor.device
    rng = capture_rng(device)
    modes = [(module, module.training) for module in loop.modules()]
    started = time.monotonic()
    rows = []
    try:
        loop.eval()
        window_config = replace(config, episode_frames=EPISODE_FRAMES, window_sampling="cycle")
        for entry in dev.entries[rank::world]:
            video = tuple(entry["video"])
            clip = load_window(entry, dev.labels[video], window_config, 0.0, episode_visit=0)
            _, metrics = pair_episode(
                loop,
                clip,
                dev.labels[video],
                teacher_forcing=0.0,
                generator=torch.Generator().manual_seed(seeded(config.seed, VERSION, video)),
                sigma=config.label_sigma,
                coordinate_weight=config.coordinate_weight,
                routing=config.sft_routing_target,
                candidates=dev.candidates[video]
                if config.candidate_objective == "ranked_set"
                else None,
                rollout_mode="greedy",
            )
            rows.append(
                dict(
                    video=list(video),
                    source=entry["source"],
                    parent=entry["parent"],
                    window=list(clip.numbers),
                    metrics=metrics,
                )
            )
        rows = gather(rows, world)
        return dict(
            version=VERSION,
            step=step,
            seconds=time.monotonic() - started,
            data=dev.identity,
            contract=loop.contract(),
            protocol=dict(
                teacher_forcing=0.0,
                rollout_mode="greedy",
                episode_frames=EPISODE_FRAMES,
                episode_visit=0,
                hflip=0.0,
                seed=config.seed,
                candidate_objective=config.candidate_objective,
            ),
            **summarize_dev(rows, dev.entries),
        )
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(rng, device)
