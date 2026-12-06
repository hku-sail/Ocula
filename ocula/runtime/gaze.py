"""Execution-only optimizations for the acquisition loop, without changing its vision tower.

``inference_policy`` returns a new policy over a frozen ``AcquisitionLoop``'s own
predictor and encoder, which are not modified. Run it under ``torch.no_grad()``.
Encoding remains sequential and uses the original tower methods, sensor,
sampling, positions, attention and reader payload. Only gaze's observation
hand-off and predictor bookkeeping change. This module is opt-in; it does not
change a checkpoint's scientific identity or the reference path.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from ocula.models.predictor import Action, GazePredictor, PositionDistribution, PredictorState
from ocula.models.qwen3 import FoveatedEncoder, Observation
from ocula.rollout import AcquisitionLoop

RUNTIME_VERSION = "gaze_only_v1"
_OUT_FIELDS = ("routing", "delta", "raw_sigma", "base", "lower", "width")


class InferenceEncoder:
    """A policy's encoder whose observations stay on its device."""

    def __init__(self, encoder: FoveatedEncoder) -> None:
        self.encoder = encoder

    def encode(self, frame: Tensor, fixation: Tensor, fovea: bool) -> Observation:
        """FoveatedEncoder.encode without its final copy to the CPU: the observation stays on the
        encoder's device."""
        layout = self.encoder.layout((int(frame.shape[-2]), int(frame.shape[-1])), fixation, fovea)
        # The exact reference encode_frames path is retained. Omitting its
        # final .cpu() avoids a full observation GPU->CPU->GPU round trip.
        return self.encoder.encode_frames([frame], [layout], [fixation])[0]


class InferencePredictor:
    """A frozen predictor's forward through `forward(predictor, ...)` (its CUDA graphs) and its
    greedy decisions with the reference CPU arithmetic and fewer transfers."""

    def __init__(self, predictor: GazePredictor, forward: Callable) -> None:
        self.predictor, self.config = predictor, predictor.config
        self._forward = forward
        self._distribution: tuple | None = None  # (out, key, distribution)

    def initial_state(self, prior: Tensor) -> PredictorState:
        """The predictor's own initial state (GazePredictor.initial_state)."""
        return self.predictor.initial_state(prior)

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[dict | None, Tensor, Tensor]:
        """forward(), as calling an nn.Module runs its forward."""
        return self.forward(*args, **kwargs)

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
        """GazePredictor.forward run through `forward(predictor, ...)`, after dropping the cached
        distribution of the previous readout."""
        # Never carry a readout into the next acquired observation. This
        # also makes predictor CUDA-graph replay safe when it reuses
        # output storage without incrementing Tensor version counters.
        self._distribution = None
        return self._forward(
            self.predictor,
            observation,
            state,
            dt=dt,
            horizon=horizon,
            elapsed=elapsed,
            readout=readout,
        )

    def _distribution_key(self, out: dict) -> tuple | None:
        # A single-entry cache only removes the duplicate calculation in decide
        # followed immediately by rollout's distribution recording. Version
        # checks retain correct behaviour when an output is edited in-place.
        # Inference-mode tensors have no version counter: conservatively bypass.
        try:
            fields = tuple((id(out[name]), out[name]._version) for name in _OUT_FIELDS)
        except (KeyError, AttributeError, RuntimeError):
            return None
        return (self.predictor._sigma, fields)

    def position_distribution(self, out: dict) -> PositionDistribution:
        """GazePredictor.position_distribution, cached for the latest unmodified readout so that
        decide() and the rollout's recording compute it once."""
        key = self._distribution_key(out)
        cached = self._distribution
        if key is not None and cached is not None and cached[0] is out and cached[1] == key:
            return cached[2]
        result = self.predictor.position_distribution(out)
        self._distribution = None if key is None else (out, key, result)
        return result

    def decide(
        self, out: dict, state: PredictorState, *, target: Sequence[float] | Tensor | None = None
    ) -> Action:
        """GazePredictor.decide with one transfer to the host and the same float64 CPU arithmetic;
        a `target`, or outputs on several devices, take the reference path."""
        if target is not None:
            return self.predictor.decide(out, state, target=target)
        distribution = self.position_distribution(out).detach()
        values = (
            distribution.cell_log_probs[:, None],
            distribution.lower,
            distribution.width,
            distribution.mu,
        )
        if len({value.device for value in values}) != 1:
            return self.predictor.decide(out, state)
        # Transfer one small packet instead of separate log-probability,
        # lower, width, selected-mu and unused selected-sigma transfers.
        # Retain reference's float64 conversion before transfer, and its
        # CPU sigmoid/coordinate arithmetic after transfer.
        packet = torch.cat(values, dim=-1).double().cpu()
        cell = int(packet[:, 0].argmax())
        lower, width, mu = packet[cell, 1:3], packet[cell, 3:5], packet[cell, 5:7]
        return Action((lower + width * torch.sigmoid(mu)).float(), cell, mu.float())

    def advance(
        self, state: PredictorState, action: Action, memory: Tensor, visits: Tensor
    ) -> PredictorState:
        """GazePredictor.advance; a CPU fixation's visit cell is computed on the CPU instead of
        being read back from the device."""
        if action.fixation.device.type != "cpu":
            return self.predictor.advance(state, action, memory, visits)
        # Reference moves the point to GPU, then float(c) synchronizes it
        # back twice solely for Python indices. Compute those indices from
        # the original CPU point after the same float32 cast instead.
        point = action.fixation.float()
        v = self.config.visit_grid
        ix, iy = (min(v - 1, max(0, math.floor(float(c) * v))) for c in point)
        fixation = action.fixation.to(memory.device).float()
        visits = visits.clone()
        if action.fovea:
            visits[iy, ix] += 1.0
        moved = (fixation - state.fixation).norm().reshape(1)
        fovea = torch.tensor([float(action.fovea)], device=moved.device)
        return PredictorState(memory, visits, torch.cat([fixation, fovea, moved]))


def inference_policy(policy: AcquisitionLoop, forward: Callable) -> AcquisitionLoop:
    """A new policy with `policy`'s settings over InferencePredictor(its predictor, `forward`)
    and InferenceEncoder(its encoder)."""
    return AcquisitionLoop(
        InferencePredictor(policy.predictor, forward),
        InferenceEncoder(policy.encoder),
        nominal_dt=policy.nominal_dt,
        prior=policy.prior,
        decode_mode=policy.decode_mode,
        ior_dwell=policy.ior_dwell,
        ior_radius=policy.ior_radius,
        initial_read=policy.initial_read,
    )
