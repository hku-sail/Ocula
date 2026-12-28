"""Action-row sampling and causal three-camera windows on the native 15 Hz clock."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ocula.models.geometry import resize_frames
from ocula.robotics.contracts import CAMERAS, GAZE_STRIDE, WINDOW
from ocula.robotics.data import SPLITS, decode, gaze_records
from ocula.utils import file_hash, stable_key
from ocula_vla.model.interface import HORIZON
from ocula_vla.normalization import ACTION_ORDER, GRIPPERS, ActionNormalizer


def action_statistics(actions, mode):
    """Fit once across real action rows, before any padding or window sampling."""
    if mode not in ("q99", "min_max"):
        raise ValueError("unknown action normalization")
    values = np.concatenate(actions).astype(np.float32, copy=False)
    if values.ndim != 2 or values.shape[1] != 14 or not np.isfinite(values).all():
        raise ValueError("invalid actions")
    bounds = {"min": values.min(0), "max": values.max(0)}
    if mode == "q99":
        bounds["q01"], bounds["q99"] = np.quantile(values, [0.01, 0.99], axis=0).astype(np.float32)
    for key, bound in bounds.items():
        bound[list(GRIPPERS)] = float(key in ("max", "q99"))
    action = {key: value.tolist() for key, value in bounds.items()}
    action.update(norm_mode=mode, mask=[i not in GRIPPERS for i in range(14)])
    return dict(
        ocula_robotwin=dict(
            action=action,
            dim_order=ACTION_ORDER,
            gripper_indices=list(GRIPPERS),
            gripper_threshold=0.49,
            num_transitions=len(values),
        )
    )


def window_rows(length, row):
    """Adjacent windows share a context tick, but own disjoint action rows."""
    if not 0 <= row < length:
        raise ValueError("row outside episode")
    ordinal = max(0, (row // GAZE_STRIDE - 1) // (WINDOW - 1))
    start = ordinal * (WINDOW - 1) * GAZE_STRIDE
    stop = min(start + WINDOW * GAZE_STRIDE, length)
    return np.arange(start, stop, GAZE_STRIDE), np.arange(
        start + (GAZE_STRIDE if start else 0), stop
    )


@dataclass(frozen=True)
class Window:
    frames: torch.Tensor
    steps: np.ndarray
    labels: np.ndarray
    label_mask: np.ndarray
    images: torch.Tensor
    anchors: np.ndarray
    languages: tuple[str, ...]
    actions: np.ndarray
    action_mask: np.ndarray

    @property
    def slots(self):
        return np.searchsorted(self.steps, self.anchors, side="right") - 1


@dataclass(frozen=True)
class Demonstration:
    videos: tuple[Path, ...]
    actions: np.ndarray
    languages: tuple[str, ...]
    labels: tuple[dict, ...]

    def window(self, config, normalizer, row, seed):
        steps, candidates = window_rows(len(self.actions), row)
        count = config.action_anchors_per_window
        anchors = np.random.default_rng(seed).choice(
            candidates, count, replace=len(candidates) < count
        )
        labels = np.zeros((3, len(steps), 2), dtype=np.float32)
        mask = np.zeros(labels.shape[:2], dtype=bool)
        for camera, points in enumerate(self.labels):
            for tick, index in enumerate(steps):
                if index in points:
                    labels[camera, tick] = points[index]
                    mask[camera, tick] = True
        last = max(int(anchors.max()), int(steps[mask.any(0)].max(initial=0)))
        steps = steps[steps <= last]
        indices = np.union1d(steps, anchors)
        decoded = torch.stack(
            [
                resize_frames(
                    decode(video, indices, config.source_hw, config.source_hw),
                    config.input_resize_hw,
                )
                for video in self.videos
            ]
        ).permute(0, 1, 3, 4, 2)
        rows = anchors[:, None] + np.arange(HORIZON)
        valid = rows < len(self.actions)
        values = self.actions[rows.clip(max=len(self.actions) - 1)]
        return Window(
            decoded[:, np.searchsorted(indices, steps)],
            steps,
            labels[:, : len(steps)],
            mask[:, : len(steps)],
            decoded[:, np.searchsorted(indices, anchors)],
            anchors,
            tuple(self.languages[i] for i in anchors),
            normalizer.normalize(values),
            np.broadcast_to(valid[..., None], values.shape).copy(),
        )


def read_actions(path, episode):
    import pyarrow.parquet as pq

    complete = episode.get("complete_camera_parent") is not False
    columns = ["action", "task_index"] if complete else ["action"]
    with pq.ParquetFile(path) as source:
        table = source.read(columns=columns, use_threads=False)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if actions.shape != (episode["length"], 14) or not len(actions):
        raise ValueError("action dimensions or episode length mismatch")
    if not complete:
        return actions, ()
    languages = tuple(episode["tasks"][str(i)] for i in table["task_index"].to_pylist())
    if any(not isinstance(s, str) or not s.strip() for s in languages):
        raise ValueError("missing instruction")
    return actions, languages


class Demonstrations:
    """Join on split, task and episode. Only the training partition supplies gaze."""

    def __init__(self, manifest: Path, config, *, gaze_manifest=None, media_root=None):
        data = json.loads(manifest.read_text())
        root = (manifest.parent / (media_root or data["data_root"])).resolve()

        def media_path(name):
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("expected a relative media path")
            return (root / path).resolve()

        self.config = config
        self.groups = {split: defaultdict(list) for split in SPLITS}
        gaze = {}
        digest = None
        if gaze_manifest is not None:
            digest, records = gaze_records(gaze_manifest, root)
            gaze = {(e.split, e.task, e.index): (subset, e) for subset, e in records}
        seen, chunks = set(), []
        for ep in data["episodes"]:
            split, task = ep["dataset"].split("/")
            key = split, task, ep["episode_index"]
            if (
                key in seen
                or split not in SPLITS
                or not task
                or type(key[2]) is not int
                or key[2] < 0
            ):
                raise ValueError("invalid or duplicate demonstration")
            seen.add(key)
            # Only archive-wide extrema include incomplete parents.
            complete = ep.get("complete_camera_parent") is not False
            if not complete and config.action_norm_mode == "q99":
                continue
            path = media_path(ep["parquet"])
            actions, languages = read_actions(path, ep)
            chunks.append(actions)
            if not complete:
                continue
            if set(ep["videos"]) != set(CAMERAS):
                raise ValueError("expected three camera streams")
            videos = tuple(media_path(ep["videos"][name]) for name in CAMERAS)
            labels = ()
            if key in gaze:
                subset, record = gaze[key]
                if (
                    record.length != ep["length"]
                    or tuple(p.resolve() for p in record.videos) != videos
                ):
                    raise ValueError("gaze and action sources disagree")
                if subset == "train":
                    labels = record.labels
            self.groups[split][task].append(Demonstration(videos, actions, languages, labels))
        if not all(self.groups.values()):
            raise ValueError("balanced sampling needs both splits")
        self.statistics = action_statistics(chunks, config.action_norm_mode)
        self.normalizer = ActionNormalizer.from_statistics(self.statistics, config.action_norm_mode)
        self.identity = stable_key(file_hash(manifest), digest, self.statistics)

    def sample(self, step, *, rank=0, world=1):
        """Uniform task and episode within split, then weight windows by owned rows."""
        cfg = self.config
        size = cfg.per_device_batch_size * world
        if size % 2 or not 0 <= rank < world:
            raise ValueError("expected even global batch and valid rank")
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, step]))
        splits = np.tile([0, 1], size // 2)
        rng.shuffle(splits)
        batch = []
        for i, split in enumerate(splits):
            groups = self.groups[SPLITS[split]]
            pool = groups[sorted(groups)[rng.integers(len(groups))]]
            demo = pool[rng.integers(len(pool))]
            row = int(rng.random() * len(demo.actions))
            seed = int(rng.integers(np.iinfo(np.int64).max))
            if i // cfg.per_device_batch_size == rank:
                batch.append(demo.window(cfg, self.normalizer, row, seed))
        return batch
