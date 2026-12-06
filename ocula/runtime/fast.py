"""Fast inference runtime: every foveated read rendered with the exact sensor plan and compiled
flow, and every learned read run by a new AcquisitionLoop whose predictor forward replays CUDA
graphs. The Qwen ViT, the Reader and the evaluator's objects are unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from ocula.rollout import AcquisitionLoop
from ocula.runtime import gaze
from ocula.runtime.graph import PredictorGraphRuntime
from ocula.runtime.sensor import SensorInferenceRuntime, optimized_sensor

RUNTIME_VERSION = "fast_exact_eager_execution_v1"


class FastInferenceRuntime:
    """Fast runtime for one method panel: the sensor's raster planner for every read and, for
    each learned policy, the policy to run in its place (its predictor's forward replays CUDA
    graphs)."""

    def __init__(self, sensor: SensorInferenceRuntime, policies: Sequence[AcquisitionLoop]) -> None:
        self.sensor = sensor
        self.predictor_graph = PredictorGraphRuntime([policy.predictor for policy in policies])
        self._policies = {
            policy: gaze.inference_policy(policy, self.predictor_graph.forward)
            for policy in dict.fromkeys(policies)
        }

    def policy(self, policy: AcquisitionLoop) -> AcquisitionLoop:
        """The policy that runs in place of `policy`."""
        return self._policies[policy]

    def identity(self) -> dict:
        """Versions and settings of the runtime and its parts (the evaluator's execution
        configuration)."""
        return dict(
            runtime=RUNTIME_VERSION,
            sensor=self.sensor.identity(),
            gaze=gaze.RUNTIME_VERSION,
            predictor_graph=self.predictor_graph.identity(),
        )

    @property
    def stats(self) -> dict:
        """Counters of the runtime's parts so far (the evaluator records them per rank)."""
        return dict(
            policies=len(self._policies),
            sensor=self.sensor.stats,
            predictor_graph=self.predictor_graph.stats,
        )


@contextmanager
def fast_runtime(policies: Sequence[AcquisitionLoop]) -> Iterator[FastInferenceRuntime]:
    """Fast inference runtime while the context is open (the sensor's compiled flow needs it)."""
    with optimized_sensor() as sensor:
        yield FastInferenceRuntime(sensor, policies)
