"""Optional CUDA launch reduction for the frozen gaze predictor alone.

This module leaves the vision tower, attention kernels, sampling and CPU decision
arithmetic unchanged. A graph replays the predictor's existing tensor operations
for one observation; observations remain causally sequential. Graphs are keyed by
tensor shapes, strides, dtypes and arithmetic settings: the core never reads
``Observation.layout``, and the normalized patch boxes and source-pixel sizes are
graph inputs copied before every replay, so one graph serves every source size with
the same tensor shapes. Capturing a graph has a one-time cost, recorded separately
from replay.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from weakref import WeakKeyDictionary

import numpy as np
import torch
from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from ocula.models.predictor import GazePredictor, PredictorState
from ocula.models.qwen3 import Observation

GRAPH_VERSION = "gaze_predictor_eager_cuda_graph_v2"


@dataclass
class _PredictorCache:
    fingerprint: tuple
    entries: OrderedDict = field(default_factory=OrderedDict)
    captures: int = 0
    setup_wall_s: float = 0.0
    setup_allocated_delta_bytes: int = 0


# Values contain tensor storage/graphs only, never a Python predictor or a
# callable closing over one. Weak ownership therefore does not keep a retired
# model alive.
_CACHES: WeakKeyDictionary = WeakKeyDictionary()


def _fingerprint(predictor: GazePredictor) -> tuple:
    def identity(tensor: Tensor) -> tuple:
        return (
            id(tensor),
            tensor.data_ptr(),
            tensor._version,
            tensor.dtype,
            tensor.device,
            tuple(tensor.shape),
            tensor.requires_grad,
        )

    return (
        tuple((name, identity(tensor)) for name, tensor in predictor.named_parameters()),
        tuple((name, identity(tensor)) for name, tensor in predictor.named_buffers()),
        repr(predictor.config),
        predictor._sigma,
        tuple(module.training for module in predictor.modules()),
    )


def _host_boxes(observation: Observation) -> Tensor:
    """Exactly the CPU normalization in GazePredictor._boxes, before .to()."""
    height, width = observation.layout.size_hw
    boxes = torch.from_numpy(np.asarray(observation.layout.patch_boxes(), dtype=np.float32))
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return boxes / scale


def _metadata(
    predictor: GazePredictor,
    observation: Observation,
    *,
    dt: float,
    horizon: float,
    elapsed: float,
) -> Tensor:
    """One host buffer for the original scalar constants and untransformed times."""
    height, width = observation.layout.size_hw
    # The original time/pixel tensors use the default dtype. Keeping the scalar
    # decay in that dtype also matches multiplication of float32 visits by a
    # Python scalar; other predictor dtypes are intentionally not supported.
    return torch.tensor(
        [
            dt,
            horizon,
            elapsed,
            2.0 ** (-dt / predictor.config.visit_half_life),
            1.0 / width,
            1.0 / height,
        ]
    )


def _predictor_core(
    predictor: GazePredictor,
    observation: Observation,
    state: PredictorState,
    boxes: Tensor,
    metadata: Tensor,
) -> tuple[dict, Tensor, Tensor]:
    """The original eager tensor operations, with host inputs already prepared.

    Separating this core permits CPU parity tests independently of CUDA graph
    availability. No fusion, alternate attention backend or precision conversion
    is introduced here. CPU validation replaces only the original _inset boolean
    check, which cannot execute while capturing a CUDA stream.
    """
    visits = state.visits * metadata[3]
    time_values = metadata[:3].log1p()
    memory, context = predictor._observe(
        observation, state.memory, state.last_action, visits, time_values
    )
    fixation = state.fixation.detach()
    lower, width = boxes[:, :2], boxes[:, 2:] - boxes[:, :2]
    centres = (lower + boxes[:, 2:]) / 2
    inset = metadata[4:] / width
    base = predictor.base(fixation, inset, lower, width)
    assert observation.deep is not None
    patches = predictor._patch_features(
        observation.deep.flatten(0, 1), centres, width.clamp_min(1e-6), fixation
    )
    tokens = observation.xy.to(predictor.device).float()
    out = predictor._readout(
        memory, context, patches, visits, fixation, base, tokens, centres, width
    )
    out.update(lower=lower, width=width)
    return out, memory, visits


def _validate_boxes(boxes: Tensor, metadata: Tensor) -> None:
    widths = boxes[:, 2:] - boxes[:, :2]
    if (metadata[4:] / widths >= 0.5).any():
        raise ValueError("a cell is narrower than two source pixels")


@dataclass
class _Entry:
    observation: Observation
    state: PredictorState
    boxes: Tensor
    metadata: Tensor
    graph: torch.cuda.CUDAGraph
    outputs: tuple[dict, Tensor, Tensor] | None = None

    def copy_inputs(
        self, observation: Observation, state: PredictorState, boxes: Tensor, metadata: Tensor
    ) -> None:
        assert observation.features is not None and observation.deep is not None
        assert self.observation.features is not None and self.observation.deep is not None
        for target, source in (
            (self.observation.features, observation.features),
            (self.observation.deep, observation.deep),
            (self.observation.xy, observation.xy),
            (self.observation.extent, observation.extent),
            (self.state.memory, state.memory),
            (self.state.visits, state.visits),
            (self.state.last_action, state.last_action),
            (self.boxes, boxes),
            (self.metadata, metadata),
        ):
            target.copy_(source)


class PredictorGraphRuntime:
    """CUDA graphs of frozen predictors' readout, run by ``forward(predictor, ...)``.

    The predictors are not modified. Do not change their parameters, module
    modes/devices, attention backends or global arithmetic settings while the
    runtime is in use. Forward outputs are cloned because the rollout retains
    earlier distributions and graph storage is overwritten by each replay.
    Dispatch instrumentation (including FLOP counting) falls back to exactly one
    original eager call instead of hiding work in replay.
    """

    def __init__(self, predictors: Sequence[GazePredictor], max_entries: int = 8) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.predictors = tuple({id(p): p for p in predictors}.values())
        if any(not isinstance(p, GazePredictor) for p in self.predictors):
            raise TypeError("PredictorGraphRuntime expects GazePredictor instances")
        self.max_entries = max_entries
        self._caches: dict[GazePredictor, _PredictorCache] = {}
        self._counts = dict(
            graph_captures=0,
            graph_replays=0,
            graph_evictions=0,
            eager_last_observations=0,
            eager_instrumented_calls=0,
            setup_wall_s=0.0,
            setup_allocated_delta_bytes=0,
            setup_peak_device_allocated_bytes=0,
            cache_invalidations=0,
        )
        for predictor in self.predictors:
            self._frozen(predictor)
            fingerprint = _fingerprint(predictor)
            cache = _CACHES.get(predictor)
            if cache is None or cache.fingerprint != fingerprint:
                if cache is not None:
                    self._counts["cache_invalidations"] += 1
                cache = _CACHES[predictor] = _PredictorCache(fingerprint)
            self._caches[predictor] = cache
            while len(cache.entries) > self.max_entries:
                cache.entries.popitem(last=False)
                self._counts["graph_evictions"] += 1

    def identity(self) -> dict:
        """The runtime's version and its graph limit per predictor (max_entries)."""
        return dict(runtime=GRAPH_VERSION, max_entries=self.max_entries)

    @property
    def stats(self) -> dict:
        """Capture, replay, eviction and eager-call counters and setup costs, for this runtime and
        for the persistent graph caches it uses."""
        return dict(
            self._counts,
            graph_entries=sum(len(cache.entries) for cache in self._caches.values()),
            persistent_captures=sum(cache.captures for cache in self._caches.values()),
            persistent_setup_wall_s=sum(cache.setup_wall_s for cache in self._caches.values()),
            persistent_setup_allocated_delta_bytes=sum(
                cache.setup_allocated_delta_bytes for cache in self._caches.values()
            ),
        )

    def _cache_for(self, predictor: GazePredictor) -> _PredictorCache:
        return self._caches[predictor]

    @staticmethod
    def _frozen(predictor: GazePredictor) -> None:
        if predictor.training or any(module.training for module in predictor.modules()):
            raise RuntimeError("predictor graph requires eval-mode modules")
        if any(parameter.requires_grad for parameter in predictor.parameters()):
            raise RuntimeError("predictor graph requires frozen parameters")
        if predictor.device.type != "cuda":
            raise RuntimeError("predictor graph requires a CUDA predictor")
        if any(parameter.dtype != torch.float32 for parameter in predictor.parameters()):
            raise RuntimeError("predictor graph requires the original float32 predictor")
        if torch.get_default_dtype() != torch.float32:
            raise RuntimeError("predictor graph requires the original float32 default dtype")

    def _key(
        self, predictor: GazePredictor, observation: Observation, state: PredictorState
    ) -> tuple:
        tensors = (
            observation.features,
            observation.deep,
            observation.xy,
            observation.extent,
            state.memory,
            state.visits,
            state.last_action,
        )
        if any(tensor is None for tensor in tensors):
            raise ValueError("predictor graph requires predictor tap features and patches")
        if any(tensor.requires_grad for tensor in tensors if tensor is not None):
            raise RuntimeError("predictor graph requires detached inference inputs")
        # The source size is no key: it enters the graph through the boxes and metadata.
        return (
            id(predictor),
            str(predictor.device),
            tuple((tuple(t.shape), str(t.dtype), tuple(t.stride())) for t in tensors),
            torch.is_autocast_enabled("cuda"),
            str(torch.get_autocast_dtype("cuda")),
            bool(torch.backends.cuda.matmul.allow_tf32),
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.cudnn_sdp_enabled(),
        )

    def _capture(
        self,
        predictor: GazePredictor,
        observation: Observation,
        state: PredictorState,
        boxes: Tensor,
        metadata: Tensor,
    ) -> _Entry:
        device = predictor.device
        started, allocated = time.perf_counter(), torch.cuda.memory_allocated(device)

        def static(tensor: Tensor) -> Tensor:
            return torch.empty_like(tensor, device=device, memory_format=torch.preserve_format)

        assert observation.features is not None and observation.deep is not None
        static_observation = replace(
            observation,
            features=static(observation.features),
            deep=static(observation.deep),
            xy=static(observation.xy),
            extent=static(observation.extent),
        )
        static_state = PredictorState(
            static(state.memory), static(state.visits), static(state.last_action)
        )
        entry = _Entry(
            static_observation,
            static_state,
            static(boxes),
            static(metadata),
            torch.cuda.CUDAGraph(),
        )
        entry.copy_inputs(observation, state, boxes, metadata)
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                _predictor_core(
                    predictor, entry.observation, entry.state, entry.boxes, entry.metadata
                )
        current.wait_stream(stream)
        with torch.cuda.graph(entry.graph, stream=stream):
            entry.outputs = _predictor_core(
                predictor, entry.observation, entry.state, entry.boxes, entry.metadata
            )
        current.wait_stream(stream)
        torch.cuda.synchronize(device)
        self._counts["graph_captures"] += 1
        self._counts["setup_wall_s"] += time.perf_counter() - started
        self._counts["setup_allocated_delta_bytes"] += (
            torch.cuda.memory_allocated(device) - allocated
        )
        self._counts["setup_peak_device_allocated_bytes"] = max(
            self._counts["setup_peak_device_allocated_bytes"],
            torch.cuda.max_memory_allocated(device),
        )
        cache = self._cache_for(predictor)
        cache.captures += 1
        cache.setup_wall_s += time.perf_counter() - started
        cache.setup_allocated_delta_bytes += torch.cuda.memory_allocated(device) - allocated
        return entry

    def forward(
        self,
        predictor: GazePredictor,
        observation: Observation,
        state: PredictorState,
        *,
        dt: float,
        horizon: float,
        elapsed: float,
        readout: bool = True,
    ) -> tuple[dict | None, Tensor, Tensor]:
        """``predictor(observation, state, ...)``, its readout replayed from a CUDA graph."""
        if torch.is_grad_enabled():
            raise RuntimeError("predictor graph requires torch.no_grad()")
        if predictor.training:
            raise RuntimeError("predictor graph requires eval-mode modules")
        if not readout:
            self._counts["eager_last_observations"] += 1
            return predictor(
                observation, state, dt=dt, horizon=horizon, elapsed=elapsed, readout=False
            )
        if _get_current_dispatch_mode_stack():
            self._counts["eager_instrumented_calls"] += 1
            return predictor(
                observation, state, dt=dt, horizon=horizon, elapsed=elapsed, readout=True
            )
        key = self._key(predictor, observation, state)
        entries = self._cache_for(predictor).entries
        boxes = _host_boxes(observation)
        metadata = _metadata(predictor, observation, dt=dt, horizon=horizon, elapsed=elapsed)
        _validate_boxes(boxes, metadata)
        if key not in entries:
            entries[key] = self._capture(predictor, observation, state, boxes, metadata)
            while len(entries) > self.max_entries:
                entries.popitem(last=False)
                self._counts["graph_evictions"] += 1
        entry = entries[key]
        entries.move_to_end(key)
        entry.copy_inputs(observation, state, boxes, metadata)
        entry.graph.replay()
        self._counts["graph_replays"] += 1
        assert entry.outputs is not None
        outputs, memory, visits = entry.outputs
        return (
            {name: value.clone() for name, value in outputs.items()},
            memory.clone(),
            visits.clone(),
        )
