"""Shared fixtures: a random tiny Qwen3-VL (fp32, CPU) with the local 8B processor, no downloads, a
tiny AcquisitionLoop over it and a CPU stand-in for the predictor CUDA graphs."""

import copy
import json
import os
from pathlib import Path

import pytest
import torch

PROCESSOR_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
)
PROCESSOR = Path(
    os.environ.get("OCULA_LOCAL_PROCESSOR")
    or os.environ.get("QWEN3_LOCAL_PROCESSOR")
    or "weights/Qwen3-VL-8B-Instruct"
)


@pytest.fixture(scope="session")
def _tiny_qwen_template():
    """The tiny model, the global RNG state right after building it, and the processor."""
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    missing = [name for name in PROCESSOR_FILES if not (PROCESSOR / name).is_file()]
    if missing:
        message = (
            f"local Qwen3 processor incomplete at {PROCESSOR} (missing: {', '.join(missing)}); "
            "set OCULA_LOCAL_PROCESSOR"
        )
        if (
            os.environ.get("CI")
            or os.environ.get("OCULA_LOCAL_PROCESSOR")
            or os.environ.get("QWEN3_LOCAL_PROCESSOR")
        ):
            pytest.fail(message)
        pytest.skip(f"{message}; no downloads in tests")
    torch.set_num_threads(1)
    source = json.loads((PROCESSOR / "config.json").read_text())
    source["text_config"].update(
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=24,
        rope_scaling={
            "rope_type": "default",
            "mrope_section": [4, 4, 4],
            "mrope_interleaved": True,
        },
    )
    source["vision_config"].update(
        hidden_size=32,
        intermediate_size=64,
        depth=3,
        num_heads=4,
        out_hidden_size=48,
        deepstack_visual_indexes=[0, 1, 2],
    )
    torch.manual_seed(3)
    model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**source)).float().eval()
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        model.model.visual.pos_embed.weight.normal_()  # an APE whose interpolation matters
    processor = AutoProcessor.from_pretrained(PROCESSOR, local_files_only=True)
    return model, torch.get_rng_state(), processor


@pytest.fixture
def tiny_qwen(_tiny_qwen_template):
    """(model, processor): 3 vision blocks, each a DeepStack layer; 4 decoder layers."""
    template, rng, processor = _tiny_qwen_template
    torch.set_num_threads(1)
    model = copy.deepcopy(template)
    torch.set_rng_state(rng)
    return model, processor


@pytest.fixture
def tiny_stack(tiny_qwen):
    """(encoder, reader) over the tiny model."""
    from ocula.models.geometry import SensorConfig
    from ocula.models.qwen3 import EmbeddedReader, FoveatedEncoder
    from ocula.models.tower import FoveatedTower

    model, processor = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    encoder = FoveatedEncoder(
        model,
        tower,
        SensorConfig(pixels=16384, radius=0.1),
        weights_id="tiny",
        tap_blocks=(2, 1),
    )
    return encoder, EmbeddedReader(model, processor)


@pytest.fixture
def tiny_predictor(tiny_stack):
    """A frozen AcquisitionLoop over the tiny stack's encoder (frozen, 4,096 pixels at strength
    0.26) with a small GazePredictor whose routing head is random (a fresh one is zero)."""
    from ocula.models.geometry import SensorConfig
    from ocula.models.predictor import GazePredictor, GazePredictorConfig
    from ocula.rollout import AcquisitionLoop

    encoder, _reader = tiny_stack
    encoder.model.eval().requires_grad_(False)
    encoder.tower.eval().requires_grad_(False)
    encoder.sensor = SensorConfig(pixels=4096, alpha=0.26, radius=0.1)
    predictor = GazePredictor(
        GazePredictorConfig(
            feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
        )
    )
    with torch.no_grad():
        predictor.routing_head.weight.normal_(std=0.1)
    return AcquisitionLoop(predictor, encoder, nominal_dt=0.3).eval().requires_grad_(False)


class EagerGraphs:
    """PredictorGraphRuntime's interface, every forward eager: the CPU cannot capture CUDA graphs."""

    def __init__(self, _predictors):
        pass

    def forward(self, predictor, observation, state, **times):
        return predictor(observation, state, **times)

    def identity(self):
        return {"runtime": "cpu_test_graph_stub"}

    @property
    def stats(self):
        return {"graph_replays": 0, "graph_captures": 0}


@pytest.fixture
def cpu_graphs(monkeypatch):
    from ocula.runtime import fast

    monkeypatch.setattr(fast, "PredictorGraphRuntime", EagerGraphs)
