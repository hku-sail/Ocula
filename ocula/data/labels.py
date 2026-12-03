"""Per-frame gaze labels.

A label file is JSONL, one video per line:

    {"video": ["perception_test", "video_1234"], "parent": "...",
     "frames": {"444": {"x": 0.41, "y": 0.62}, "453": {"g": 1.0}, ...}}

Keys of `frames` are source frame numbers (a manifest's reader-clock frames, or a public video's
sampled frames); x, y are in [0, 1] (x right, y down). The optional g states how the frame is read:
1.0 uniformly, 0.0 as a fovea at (x, y); a point without g is a fovea. Teacher labels are points
(semantic_gaze.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GazeLabel:
    """One frame's label: an optional gaze point and an optional read (fovea or uniform)."""

    x: float | None = None
    y: float | None = None
    fovea: bool | None = None  # None: no read stated

    def __post_init__(self) -> None:
        if (self.x is None) != (self.y is None):
            raise ValueError(f"a gaze label needs both coordinates: {self}")
        if (
            self.x is not None
            and self.y is not None
            and not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0)
        ):
            raise ValueError(f"gaze label outside the frame: {self}")
        if self.x is None and self.fovea is None:
            raise ValueError("an empty label")

    @property
    def has_gaze(self) -> bool:
        return self.x is not None

    @classmethod
    def from_json(cls, frame: dict) -> GazeLabel:
        """A label from a `frames` entry of a label file (see the module docstring)."""
        g = frame.get("g")
        if g not in (None, 0.0, 1.0) or isinstance(g, bool):
            raise ValueError(f"g must be 1.0 (uniform) or 0.0 (fovea), got {g!r}")
        return cls(frame.get("x"), frame.get("y"), None if g is None else g == 0.0)


def write_labels(path: Path | str, rows: list[dict]) -> None:
    """Write label rows as JSONL to a new file."""
    with Path(path).open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_labels(path: Path | str) -> dict[tuple[str, ...], dict[int, GazeLabel]]:
    """Labels by video key, then by source frame number."""
    labels = {}
    with Path(path).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            video = tuple(row["video"])
            if video in labels:
                raise ValueError(f"{path}: {video} appears twice")
            labels[video] = {
                int(number): GazeLabel.from_json(frame) for number, frame in row["frames"].items()
            }
    return labels
