"""YAML configs: dataclass building, overrides and boundary errors, and the shipped configs."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from ocula.config import apply_overrides, build, load_config, load_yaml
from ocula.models.predictor import GazePredictorConfig
from ocula.training.predictor import PredictorConfig
from ocula.training.reader import ReaderConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@dataclass
class Inner:
    weights: str | None = None
    horizons: tuple[int, ...] = ()


@dataclass
class Outer:
    inner: Inner
    steps: int = 10
    name: str = "x"


def test_build_converts_tuples_and_optionals():
    cfg = build(Outer, {"inner": {"weights": "/w", "horizons": [2, 3]}, "steps": 3})
    assert cfg.inner.weights == "/w" and cfg.inner.horizons == (2, 3) and cfg.steps == 3
    assert build(Outer, {"inner": {"weights": None}}).inner.weights is None


def test_unknown_keys_are_refused_with_their_path():
    with pytest.raises(ValueError, match="inner"):
        build(Outer, {"inner": {"cache": []}})


def test_overrides_set_nested_keys_parsed_as_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("inner:\n  weights: /a\nsteps: 5\n")
    cfg = load_config(Outer, path, ["steps=7", "inner.horizons=[2]", "name=run"])
    assert cfg.steps == 7 and cfg.inner.horizons == (2,) and cfg.name == "run"
    assert cfg.inner.weights == "/a"
    with pytest.raises(ValueError, match=r"key\.path=value"):
        apply_overrides({}, ["steps"])
    with pytest.raises(ValueError, match="non-mapping"):
        apply_overrides({"steps": 5}, ["steps.x=1"])


def test_json_scientific_notation_keeps_numeric_types(tmp_path):
    @dataclass
    class Numbers:
        lr: float
        epsilon: float
        count: int

    path = tmp_path / "generated.json"
    source = dict(lr=3e-5, epsilon=1e-9, count=2)
    path.write_text(json.dumps(source))
    assert "3e-05" in path.read_text()
    parsed = load_yaml(path)
    assert type(parsed["lr"]) is float and type(parsed["epsilon"]) is float
    assert type(parsed["count"]) is int
    config = load_config(Numbers, path)
    assert config.lr == 3e-5 and config.epsilon == 1e-9 and config.count == 2


def test_yaml_parsing_semantics_are_preserved(tmp_path):
    path = tmp_path / "existing.yaml"
    path.write_text("lr: 3.0e-05\nquoted: '3e-05'\nbare: 3e-05\n")
    assert load_yaml(path) == {"lr": 3e-5, "quoted": "3e-05", "bare": "3e-05"}
    path.write_text("")
    assert load_yaml(path) == {}


@pytest.mark.parametrize("contents", ["[]", "null", "false", '"config"'])
def test_json_configuration_requires_an_object(tmp_path, contents):
    path = tmp_path / "invalid.json"
    path.write_text(contents)
    with pytest.raises(ValueError, match="top level must be a mapping"):
        load_yaml(path)


@pytest.mark.parametrize("vision_hidden_dim", [1024, 1152])
def test_the_train_configuration_uses_the_backbone_feature_width(vision_hidden_dim):
    config = build(PredictorConfig, dict(manifest="m", weights="w"))
    assert config.predictor_config(vision_hidden_dim) == GazePredictorConfig(
        feature_dim=2 * vision_hidden_dim
    )
    assert config.tap_blocks == (24, 18)
    single = build(PredictorConfig, dict(manifest="m", weights="w", tap_blocks=[18]))
    assert single.predictor_config(vision_hidden_dim).feature_dim == vision_hidden_dim


@pytest.mark.parametrize(
    "config_class, name",
    [
        (ReaderConfig, "reader/warp.yaml"),
        (PredictorConfig, "predictor/ranked_set.yaml"),
    ],
)
def test_the_shipped_configs_load(config_class, name):
    assert isinstance(load_config(config_class, CONFIGS / name), config_class)
