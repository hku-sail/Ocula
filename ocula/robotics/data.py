"""Dense three-view labels on the original RoboTwin action clock."""

from __future__ import annotations

import json
import os
import signal
import traceback
from collections import defaultdict
from dataclasses import dataclass, replace
from multiprocessing import get_context, resource_sharer, resource_tracker
from multiprocessing.util import Finalize
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from ocula.robotics.contracts import CAMERAS, GAZE_STRIDE, WINDOW
from ocula.utils import file_hash, stable_key

SPLITS = ("Clean", "Randomized")


def _slice_kind(packet, width):
    """Return the slice type only when the entire AVCC packet is safe to classify."""
    data = memoryview(packet)
    offset = 0
    kind = None
    while offset + width <= len(data):
        size = int.from_bytes(data[offset : offset + width], "big")
        offset += width
        if not size or offset + size > len(data):
            return None
        header = data[offset]
        offset += size
        unit = header & 31
        if header & 0x80 or (unit in (6, 9) and header & 0x60):
            return None
        if unit in (6, 9):  # SEI and access-unit delimiters
            continue
        if unit == 5:
            current = "idr"
        elif unit == 1 and not (header & 0x60):
            current = "disposable"
        else:
            return None
        if kind and kind != current:
            return None
        kind = current
    return kind if offset == len(data) else None


def _avcc_frames(container, stream, wanted):
    """Index presentation order before selecting the last usable IDR in decode order."""
    codec = stream.codec_context
    extra = codec.extradata
    if codec.name != "h264" or not extra or len(extra) < 5 or extra[0] != 1:
        return None
    width = (extra[4] & 3) + 1
    packets = [p for p in container.demux(stream) if p.size]
    pts = [p.pts for p in packets]
    if (
        not pts
        or None in pts
        or len(set(pts)) != len(pts)
        or min(pts) < max(0, stream.start_time or 0)
        or stream.frames != len(pts)
        or max(wanted) >= len(pts)
        or any(p.is_corrupt or p.is_discard for p in packets)
    ):
        return None
    order = {stamp: i for i, stamp in enumerate(sorted(pts))}
    start = 0
    first = min(wanted)
    for i, p in enumerate(packets):
        if p.is_keyframe and order[p.pts] <= first and _slice_kind(p, width) == "idr":
            start = i
    found = {}
    for packet in [*packets[start:], None]:
        if (
            packet is not None
            and order[packet.pts] not in wanted
            and _slice_kind(packet, width) == "disposable"
        ):
            continue
        for frame in codec.decode(packet):
            if frame.is_corrupt or frame.pts not in order:
                return None
            index = order[frame.pts]
            if index in wanted:
                if index in found:
                    return None
                found[index] = frame
        if len(found) == len(wanted):
            return found
    return None


def decode(path: Path, indices, source_hw, resize_hw):
    """Use precise AVCC reads when possible, otherwise reopen for sequential decoding."""
    wanted = set(indices)
    if not wanted or min(wanted) < 0:
        raise ValueError("invalid video selection")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        try:
            frames = _avcc_frames(container, stream, wanted)
        except av.error.FFmpegError:
            frames = None
    if frames is None:
        frames = {}
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            for i, frame in enumerate(container.decode(stream)):
                if i in wanted:
                    frames[i] = frame
                if len(frames) == len(wanted):
                    break
    if frames.keys() != wanted:
        raise ValueError(f"missing source frames in {path}")
    images = {}
    for i, frame in frames.items():
        if (frame.height, frame.width) != tuple(source_hw):
            raise ValueError(f"unexpected source dimensions in {path}")
        rgb = frame.to_ndarray(format="rgb24")
        if tuple(resize_hw) != tuple(source_hw):
            rgb = np.asarray(
                Image.fromarray(rgb).resize(tuple(reversed(resize_hw)), Image.Resampling.BICUBIC)
            )
        images[i] = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
    return torch.stack([images[i] for i in indices])


class StepDataset(torch.utils.data.Dataset):
    """Map absolute training steps to already sampled, decoded batches."""

    def __init__(self, sample, cancelled):
        self.sample = sample
        self.cancelled = cancelled

    def __getitem__(self, step):
        if self.cancelled.is_set():
            return None
        batch = self.sample(step)
        return None if self.cancelled.is_set() else batch


def _init_worker(worker_id):
    # torchrun signals the training process group. Keep workers available
    # until the current batch has reached its checkpoint boundary.
    os.setpgid(0, 0)
    # Close the descriptor socket before multiprocessing unlinks its NFS directory.
    Finalize(None, resource_sharer.stop, exitpriority=1)


def _identity(batch):
    return batch


def step_batches(sample, start, end, workers, prefetch=2):
    steps = range(start, end)
    if not workers or not steps:
        yield from map(sample, steps)
        return
    # The shared semaphore tracker stays in torchrun's process group. Only
    # the tracker should inherit a blocked SIGUSR1, never the workers.
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    try:
        resource_tracker.ensure_running()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
    requests = (step for step in steps)
    context = get_context("spawn")
    cancelled = context.Event()
    loader = torch.utils.data.DataLoader(
        StepDataset(sample, cancelled),
        sampler=requests,
        batch_size=None,
        num_workers=workers,
        prefetch_factor=prefetch,
        persistent_workers=False,
        worker_init_fn=_init_worker,
        multiprocessing_context=context,
        collate_fn=_identity,
        generator=torch.Generator(),
    )
    batches = iter(loader)
    try:
        yield from batches
    except BaseException as error:
        cancelled.set()
        requests.close()
        # Only drain on consumer close. A failed loader may wait indefinitely
        # for the next item assigned to a dead worker.
        if isinstance(error, GeneratorExit):
            for _ in range(workers * prefetch + 1):
                try:
                    next(batches)
                except Exception:
                    break
        else:
            # Release the loader and any interrupted tensor transfer before
            # propagating the failure, even if the caller retains the exception.
            traceback.clear_frames(error.__traceback__)
            if error.__cause__ is not None:
                traceback.clear_frames(error.__cause__.__traceback__)
            del batches
        raise


@dataclass(frozen=True)
class Episode:
    split: str
    task: str
    index: int
    length: int
    videos: tuple[Path, ...]
    labels: tuple[dict[int, tuple[float, float]], ...]

    @property
    def parent(self):
        return f"{self.split}/{self.task}/episode_{self.index:06d}"


def gaze_records(path: Path, media_root=None):
    manifest = json.loads(path.read_text())
    root = path.parent / Path(media_root or manifest["data_root"])
    trajectories = path.parent / manifest["trajectories"]["path"]
    digest = file_hash(trajectories)
    if manifest["trajectories"].get("sha256", digest) != digest:
        raise ValueError("gaze trajectory checksum mismatch")

    def read():
        seen = set()
        with trajectories.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("complete_camera_parent"):
                    continue
                split, task, index, length = (
                    row[k] for k in ("split", "task", "episode_index", "length")
                )
                key = (split, task, index)
                if (
                    split not in SPLITS
                    or not isinstance(task, str)
                    or not task
                    or type(index) is not int
                    or index < 0
                    or type(length) is not int
                    or length < 1
                    or key in seen
                ):
                    raise ValueError(f"invalid or duplicate episode {key}")
                seen.add(key)
                videos, labels = [], []
                for name in CAMERAS:
                    camera = row["cameras"].get(name)
                    if not camera or not camera.get("video"):
                        raise ValueError(f"missing camera {name}")
                    videos.append(root / camera["video"])
                    points = {}
                    for frame, value in (camera.get("frames") or {}).items():
                        number = int(frame)
                        xy = float(value["x"]), float(value["y"])
                        if (
                            number in points
                            or not 0 < number < length
                            or number % GAZE_STRIDE != 0
                            or not all(0 <= x <= 1 for x in xy)
                        ):
                            raise ValueError("invalid gaze label")
                        points[number] = xy
                    labels.append(points)
                if row["gaze_split"] not in ("train", "val", "dev", "test"):
                    raise ValueError("unknown gaze split")
                yield row["gaze_split"], Episode(*key, length, tuple(videos), tuple(labels))

    return stable_key(file_hash(path), digest), read()


@dataclass(frozen=True)
class GazeWindow:
    episode: Episode
    ordinal: int
    frames: tuple[int, ...]

    decoded: tuple | None = None

    def views(self, config):
        if self.decoded is not None:
            yield from self.decoded
            return
        for name, video, labels in zip(
            CAMERAS, self.episode.videos, self.episode.labels, strict=True
        ):
            targets = [labels.get(i) for i in self.frames[1:]]
            if any(point is not None for point in targets):
                frames = decode(video, self.frames, config.source_hw, config.input_resize_hw)
                yield name, frames, targets


class GazeDataset:
    """Uniform tasks and episodes per split, then windows weighted by valid next points."""

    def __init__(self, path: Path, media_root=None):
        self.identity, records = gaze_records(path, media_root)
        self.groups = {split: defaultdict(list) for split in SPLITS}
        self.validation = {split: [] for split in SPLITS}
        counts = defaultdict(int)
        for split, episode in records:
            windows, weights = [], []
            ticks = range(0, episode.length, GAZE_STRIDE)
            for i, start in enumerate(range(0, len(ticks) - 1, WINDOW - 1)):
                numbers = tuple(ticks[start : start + WINDOW])
                valid = sum(t in camera for t in numbers[1:] for camera in episode.labels)
                if valid:
                    windows.append(GazeWindow(episode, i, numbers))
                    weights.append(valid)
            if not windows:
                continue
            if split == "train":
                cdf = np.cumsum(weights, dtype=np.float64)
                self.groups[episode.split][episode.task].append((windows, cdf / cdf[-1]))
            elif episode.split == "Clean":
                self.validation["Clean"].extend(windows)
            elif counts[episode.task] < 2:
                counts[episode.task] += 1
                self.validation["Randomized"].extend(windows)

    def sample(self, config, step):
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, step]))
        n = round(config.global_batch * config.clean_ratio)
        splits = ["Clean"] * n + ["Randomized"] * (config.global_batch - n)
        rng.shuffle(splits)
        batch = []
        for split in splits:
            tasks = sorted(self.groups[split])
            if not tasks:
                raise ValueError(f"no labeled training episodes for {split}")
            episodes = self.groups[split][tasks[rng.integers(len(tasks))]]
            windows, cdf = episodes[rng.integers(len(episodes))]
            batch.append(windows[np.searchsorted(cdf, rng.random(), side="right")])
        return batch

    def batch(self, step, *, config, rank, world):
        windows = self.sample(config, step)[rank::world]
        if not config.num_workers:
            return windows
        return [replace(w, decoded=tuple(w.views(config))) for w in windows]
