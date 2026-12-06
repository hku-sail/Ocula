"""Ocula: Active sparse perception for video understanding."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ocula.models.geometry import SensorConfig as SensorConfig
    from ocula.models.predictor import GazePredictor as GazePredictor
    from ocula.models.predictor import GazePredictorConfig as GazePredictorConfig
    from ocula.models.predictor import PredictorState as PredictorState
    from ocula.pipeline import GazeOutput as GazeOutput
    from ocula.pipeline import OculaPipeline as OculaPipeline
    from ocula.pipeline import StepFixation as StepFixation
    from ocula.pipeline import VideoRepresentation as VideoRepresentation
    from ocula.rollout import AcquisitionLoop as AcquisitionLoop

_EXPORTS = {
    "AcquisitionLoop": "rollout",
    "GazeOutput": "pipeline",
    "GazePredictor": "models.predictor",
    "GazePredictorConfig": "models.predictor",
    "OculaPipeline": "pipeline",
    "PredictorState": "models.predictor",
    "SensorConfig": "models.geometry",
    "StepFixation": "pipeline",
    "VideoRepresentation": "pipeline",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
