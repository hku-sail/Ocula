"""Offline end-to-end policy round trip with a real, small Qwen3-VL."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from ocula.models.qwen3 import REPEATED_SINGLE
from ocula_vla import OculaVLAPolicy
from ocula_vla.model.interface import OculaVLA, OculaVLAInterface
from ocula_vla.normalization import ACTION_ORDER, ActionNormalizer


def build_policy(tiny_predictor, processor):
    encoder = tiny_predictor.encoder
    encoder.observation_unit = REPEATED_SINGLE
    encoder.pair_input = "copy_first"
    encoder.tower.live_stem = True
    tiny_predictor.nominal_dt = 0.6
    tiny_predictor.initial_read = "centre_warp"
    interface = OculaVLAInterface(tiny_predictor, processor, (96, 96))
    return OculaVLA(interface).eval()


def statistics():
    return {
        "ocula_robotwin": dict(
            dim_order=ACTION_ORDER,
            gripper_indices=[6, 13],
            gripper_threshold=0.49,
            action=dict(
                norm_mode="q99",
                q01=np.linspace(-2, -1, 14).tolist(),
                q99=np.linspace(1, 3, 14).tolist(),
                mask=[i not in (6, 13) for i in range(14)],
            ),
        )
    }


def test_standalone_roundtrip(tiny_predictor, tiny_qwen, tmp_path):
    backbone, processor = tiny_qwen
    model = build_policy(tiny_predictor, processor)
    stats = statistics()
    spec = dict(
        source_hw=[72, 96],
        base_model="tiny",
        base_revision="test",
        action_norm_mode="q99",
        robotics_transfer={"input_resize_hw": [96, 96]},
        contract=tiny_predictor.contract(),
        dtype="float32",
    )
    (tmp_path / "policy_config.json").write_text(
        json.dumps(dict(format="ocula_vla_v1", framework=dict(ocula=spec)))
    )
    (tmp_path / "dataset_statistics.json").write_text(json.dumps(stats))
    backbone.config.save_pretrained(tmp_path)
    processor.save_pretrained(tmp_path)
    weight = backbone.model.language_model.layers[0].self_attn.q_proj.weight
    with torch.no_grad():
        weight[0, 0] = 1.000123
    assert weight[0, 0] != weight[0, 0].bfloat16().float()
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state, tmp_path / "policy.safetensors")
    restored = OculaVLAPolicy.from_pretrained(tmp_path, local_files_only=True)
    assert all(torch.equal(v, restored.model.state_dict()[k]) for k, v in state.items())
    assert all(not b.is_meta for b in restored.model.buffers())
    reloaded = restored.model.qwen_vl_interface.reader.tokenizer
    for text in ("Pick 42 objects. 抓取瓶子\uff01", "A\nB", "<|fim_pad|>" * 50):
        assert reloaded.encode(text) == processor.tokenizer.encode(text)
    original = OculaVLAPolicy(
        model, ActionNormalizer.from_statistics(stats, "q99"), source_hw=(72, 96)
    )
    original.reset("pick up the bottle")
    restored.reset("pick up the bottle")
    rng = np.random.default_rng(47)
    for n in (0, 9, 18, 27, 36):
        frames = rng.integers(0, 256, (3, 72, 96, 3), dtype=np.uint8)
        np.testing.assert_array_equal(original.step(frames, n), restored.step(frames, n))
        np.testing.assert_array_equal(original.fixations, restored.fixations)
        np.testing.assert_array_equal(original.action_chunk, restored.action_chunk)
        assert restored.action_chunk.shape == (50, 14)
        assert np.isfinite(restored.action_chunk).all()
    manifest = tmp_path / "policy_config.json"
    valid = manifest.read_text()
    for taps in ([], [-1, 1], [3, 1], [1], [True, 1]):
        invalid = json.loads(valid)
        invalid["framework"]["ocula"]["contract"]["encoder"]["tap_blocks"] = taps
        manifest.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="tap_blocks"):
            OculaVLAPolicy.from_pretrained(tmp_path, local_files_only=True)
    invalid = json.loads(valid)
    invalid["framework"]["ocula"]["contract"]["initial_read"] = "uniform"
    manifest.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="contract mismatch"):
        OculaVLAPolicy.from_pretrained(tmp_path, local_files_only=True)
    manifest.write_text(valid)
    key = "action_model.model.fc2.weight"
    assert torch.equal(state[key], restored.model.state_dict()[key])
    reset = OculaVLAPolicy.from_pretrained(
        tmp_path, local_files_only=True, execute_horizon=18, window_mode="reset"
    )
    assert reset.metadata["execute_horizon"] == 18 and reset.metadata["window_mode"] == "reset"
    del state[key]
    # Keep the live memory mapping intact while testing an incomplete replacement.
    save_file(state, tmp_path / "incomplete.safetensors")
    (tmp_path / "incomplete.safetensors").replace(tmp_path / "policy.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        OculaVLAPolicy.from_pretrained(tmp_path, local_files_only=True)


@pytest.mark.parametrize(("dt", "mode"), [(0.3, "greedy"), (0.6, "ranked_ior")])
def test_reject_clock_and_decoder(tiny_predictor, tiny_qwen, dt, mode):
    build_policy(tiny_predictor, tiny_qwen[1])
    tiny_predictor.nominal_dt, tiny_predictor.decode_mode = dt, mode
    with pytest.raises(ValueError, match="nominal_dt"):
        OculaVLAInterface(tiny_predictor, tiny_qwen[1], (96, 96))


def test_query_autocast(tiny_predictor, tiny_qwen, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    interface = build_policy(tiny_predictor, tiny_qwen[1]).qwen_vl_interface
    calls = []

    def autocast(device, dtype):
        calls.append((device, dtype))
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", autocast)
    for device in ("cpu", "cuda"):
        interface.reader = SimpleNamespace(
            device=torch.device(device), query_hidden_states=lambda *a, **kw: 1
        )
        assert interface.action_queries([], "lift") == 1
        assert len(calls) == int(device == "cuda")
    assert calls == [("cuda", torch.bfloat16)]
