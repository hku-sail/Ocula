"""An episode-local policy clocked by the number of executed actions."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch

from ocula.robotics.contracts import CAMERAS, GAZE_STRIDE, WINDOW
from ocula_vla.model.interface import ACTION_TOKEN, HORIZON

if TYPE_CHECKING:
    from ocula.models.predictor import PredictorState
    from ocula_vla.model.interface import OculaVLA
    from ocula_vla.normalization import ActionNormalizer

EXECUTE_HORIZON = 36


@dataclass(frozen=True)
class _Episode:
    count: int
    images: np.ndarray
    states: tuple[PredictorState, ...]
    raw: np.ndarray
    commands: np.ndarray
    reset_image: np.ndarray | None


class OculaVLAPolicy:
    """One continuous episode per instance. Call at every action or every gaze boundary.

    Images are uint8 [3,H,W,3] in head, left wrist, right wrist order, or a mapping
    keyed by CAMERAS. Step returns one decoded command. The latest normalized and decoded
    blocks are available through action_chunk and commands. Metadata describes the input
    and execution contract. The reset mode replays the shared boundary of each window.
    """

    def __init__(
        self,
        model: OculaVLA,
        normalizer: ActionNormalizer,
        *,
        execute_horizon: int = EXECUTE_HORIZON,
        window_mode: str = "continuous",
        source_hw: tuple[int, int] = (720, 960),
    ):
        if (
            type(execute_horizon) is not int
            or not 0 < execute_horizon <= HORIZON
            or execute_horizon % GAZE_STRIDE
        ):
            raise ValueError("execute_horizon must end on a gaze boundary within the block")
        if window_mode not in ("continuous", "reset"):
            raise ValueError("invalid window_mode")
        if (
            not isinstance(source_hw, (tuple, list))
            or len(source_hw) != 2
            or any(type(x) is not int or x <= 0 for x in source_hw)
        ):
            raise ValueError("invalid source_hw")
        self._metadata = MappingProxyType(
            dict(
                gaze_update_actions=GAZE_STRIDE,
                execute_horizon=execute_horizon,
                window_mode=window_mode,
                source_hw=tuple(source_hw),
                cameras=CAMERAS,
                gripper_threshold=0.49,
                action_norm_mode=normalizer.mode,
            )
        )
        self.model = model.eval()
        self.normalizer = normalizer
        self.instruction: str | None = None
        self._episode: _Episode | None = None

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        revision: str | None = None,
        device: str = "cpu",
        local_files_only: bool = False,
        execute_horizon: int = EXECUTE_HORIZON,
        window_mode: str = "continuous",
    ) -> OculaVLAPolicy:
        """Read one complete policy directory, or a pinned Hub snapshot."""
        from ocula_vla.model.loading import load_policy

        model, normalizer, source_hw = load_policy(
            source, revision=revision, device=device, local_files_only=local_files_only
        )
        return cls(
            model,
            normalizer,
            execute_horizon=execute_horizon,
            window_mode=window_mode,
            source_hw=source_hw,
        )

    @property
    def metadata(self) -> Mapping[str, object]:
        """Read-only policy contract, including the original camera resolution."""
        return self._metadata

    @property
    def commands(self) -> np.ndarray | None:
        """A copy of the most recent decoded 50 x 14 block, or None before the first read."""
        return None if self._episode is None else self._episode.commands.copy()

    def reset(self, instruction: str) -> None:
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or ACTION_TOKEN in instruction
        ):
            raise ValueError("invalid instruction")
        self.instruction = instruction
        self._episode = None

    @property
    def fixations(self) -> np.ndarray | None:
        """The three gaze points to use on the next read."""
        if self._episode is None:
            return None
        return torch.stack([s.fixation for s in self._episode.states]).cpu().numpy().copy()

    @property
    def action_chunk(self) -> np.ndarray | None:
        """The most recent normalized prediction, before actuator-space conversion."""
        return None if self._episode is None else self._episode.raw.copy()

    @torch.inference_mode()
    def step(
        self, images: np.ndarray | Mapping[str, np.ndarray], executed_actions: int
    ) -> np.ndarray:
        if self.instruction is None:
            raise RuntimeError("reset the episode before stepping")
        if isinstance(executed_actions, (bool, np.bool_)) or not isinstance(
            executed_actions, (int, np.integer)
        ):
            raise ValueError("expected an integer action count")
        n = int(executed_actions)
        previous = self._episode
        if previous is None:
            if n != 0:
                raise ValueError("the first observation must be at action zero")
        elif n < previous.count or n > (previous.count // GAZE_STRIDE + 1) * GAZE_STRIDE:
            raise ValueError("stale event or missing gaze boundary")
        if isinstance(images, Mapping):
            if set(images) != set(CAMERAS):
                raise ValueError("unexpected camera names")
            images = np.stack([images[k] for k in CAMERAS])
        data = np.asarray(images)
        if (
            data.ndim != 4
            or data.shape[0] != 3
            or data.shape[-1] != 3
            or min(data.shape) < 1
            or data.dtype != np.uint8
        ):
            raise ValueError("expected three nonempty RGB uint8 views")
        if data.shape[1:3] != self.metadata["source_hw"]:
            raise ValueError(f"expected source_hw={self.metadata['source_hw']}")
        index = n % self.metadata["execute_horizon"]
        if previous is not None and n == previous.count:
            if not np.array_equal(data, previous.images):
                raise ValueError("retry changed observation")
            return previous.commands[index].copy()

        snapshot = data.copy(order="C")
        reset_image = None if previous is None else previous.reset_image
        if n % GAZE_STRIDE == 0:
            prior = None if previous is None else deepcopy(previous.states)
            tick = n // GAZE_STRIDE
            if self.metadata["window_mode"] == "continuous":
                tick = min(tick, WINDOW - 1)
            elif tick:
                tick = (tick - 1) % (WINDOW - 1) + 1
                if reset_image is not None:
                    prior, _ = self.model(
                        torch.from_numpy(reset_image.copy()),
                        self.instruction,
                        None,
                        tick=0,
                        replan=False,
                    )
                reset_image = snapshot if tick == WINDOW - 1 else None
            states, block = self.model(
                torch.from_numpy(snapshot), self.instruction, prior, tick=tick, replan=index == 0
            )
            if len(states) != len(CAMERAS) or not all(
                torch.isfinite(s.fixation).all() for s in states
            ):
                raise ValueError("invalid gaze output")
        else:
            assert previous is not None
            states, block = previous.states, None
        if index == 0:
            if block is None or block.shape != (HORIZON, 14):
                raise ValueError("expected a 50 x 14 action block")
            raw = block.float().cpu().numpy().copy()
            commands = self.normalizer.denormalize(raw)
        else:
            assert previous is not None
            raw, commands = previous.raw, previous.commands
        self._episode = _Episode(n, snapshot, states, raw, commands, reset_image)
        return commands[index].copy()
