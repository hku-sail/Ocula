"""End-to-end CPU checks with a tiny multimodal decoder and real three-view video."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ocula.config import load_config
from ocula.models.geometry import resize_frames
from ocula.robotics.contracts import CAMERAS
from ocula.robotics.data import GazeDataset
from ocula_vla import OculaVLAPolicy
from ocula_vla.model.loading import LM_HEAD
from ocula_vla.training.cotrain import (
    CoTrainingConfig,
    export_policy,
    initialize,
    rollout,
    train,
    update,
)
from ocula_vla.training.data import Demonstrations, window_rows
from tests.test_robotics_adaptation import tiny_adaptation, tiny_manifest


def recipe(*, num_workers=0, **kwargs):
    return CoTrainingConfig(
        source_hw=(64, 64),
        input_resize_hw=(96, 96),
        num_warmup_steps=0,
        max_train_steps=3,
        per_device_batch_size=2,
        num_workers=num_workers,
        **kwargs,
    )


def examples(root, config):
    gaze = tiny_manifest(root)
    actions = np.random.default_rng(47).normal(size=(19, 14)).astype(np.float32)
    actions[:, 6] = 0.49
    actions[:, 13] = 0.5
    actions[0, 1] = 100
    table = pa.table(dict(action=actions.tolist(), task_index=[0] * 19))
    pq.write_table(table, root / "demo.parquet")
    actions[0, 1] = 0
    pq.write_table(
        pa.table(dict(action=actions.tolist(), task_index=[0] * 19)), root / "regular.parquet"
    )
    episodes = [
        dict(
            dataset=f"{split}/lift_pot",
            episode_index=i,
            length=19,
            videos=dict.fromkeys(CAMERAS, "camera.mp4"),
            parquet="demo.parquet" if split == "Clean" and i == 0 else "regular.parquet",
            tasks={"0": "Lift the pot."},
        )
        for split in ("Clean", "Randomized")
        for i in (0, 1)
    ]
    path = root / "demo.json"
    path.write_text(json.dumps(dict(data_root=".", episodes=episodes)))
    return Demonstrations(path, config, gaze_manifest=gaze)


def sample(dataset, *, native=False):
    demo = dataset.groups["Clean"]["lift_pot"][0]
    seed = next(
        i
        for i in range(100)
        if sum(np.random.default_rng(i).choice(19, 2, replace=False) % 9 == 0) == 1
    )
    cfg = dataset.config
    if native:
        cfg = replace(cfg, input_resize_hw=cfg.source_hw)
    return demo.window(cfg, dataset.normalizer, 0, seed)


def tiny_training(pair, root, config):
    base, processor = pair
    stage1 = tiny_adaptation(deepcopy(base))
    dataset = GazeDataset(root / "gaze_manifest.json")
    optimizer = stage1.optimizer()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        stage1.schedule(optimizer, step)
        stage1(dataset.sample(stage1.config, step), step).backward()
        optimizer.step()
    stage1.export(root, 2, "best")
    return initialize(base, processor, "tiny", root / "EXPORTS.json", config)


@pytest.mark.parametrize("mode", ["q99", "min_max"])
def test_recipe_and_actions(tmp_path, mode):
    cfg = load_config(CoTrainingConfig, Path(f"configs/robotics/policy_cotrain_{mode}.yaml"))
    assert cfg == CoTrainingConfig(action_norm_mode=mode)
    for name, rate in (("predictor", 1e-5), ("action_model", 1.5e-4)):
        assert cfg.learning_rate(name, 0) == 0
        assert cfg.learning_rate(name, 3750) == pytest.approx(rate)
        floor = 7.5e-6 if name == "action_model" else 5e-7
        assert cfg.learning_rate(name, 112500) == pytest.approx(floor, rel=1e-14, abs=0)
    dataset = examples(tmp_path, recipe(action_norm_mode=mode))
    demo, held = dataset.groups["Clean"]["lift_pot"]
    actions = dataset.normalizer.normalize(demo.actions)
    assert (actions[:, 6] == 0).all() and (actions[:, 13] == 1).all()
    if mode == "q99":
        assert actions[0, 1] > 1
    else:
        assert actions[0, 1] == 1
    assert not held.labels
    assert not Demonstrations(tmp_path / "demo.json", dataset.config).sample(0)[0].label_mask.any()
    window = sample(dataset)
    assert window.label_mask.sum() == 5
    for i, row in enumerate(window.anchors):
        assert window.action_mask[i].sum() == (19 - row) * 14
        np.testing.assert_array_equal(window.actions[i, : 19 - row], actions[row:])
    assert len(dataset.sample(1)) == 2
    for n in (1, 9, 135, 136, 144, 145, 279, 300):
        owned = {}
        for row in range(n):
            ticks, rows = window_rows(n, row)
            assert row in rows and len(ticks) <= 16 and ticks[0] % 135 == 0
            owned[ticks[0]] = rows
        np.testing.assert_array_equal(np.concatenate(list(owned.values())), np.arange(n))


def test_symlinked_media(tmp_path):
    source = tmp_path / "blobs"
    source.mkdir()
    cfg = recipe()
    original = examples(source, cfg)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for path in source.iterdir():
        (snapshot / path.name).symlink_to(path)
    linked = Demonstrations(
        snapshot / "demo.json", cfg, gaze_manifest=snapshot / "gaze_manifest.json"
    )
    assert linked.identity == original.identity
    assert torch.equal(sample(linked).frames, sample(original).frames)


def test_window_resize_matches_per_tick_reads(tmp_path):
    cfg = recipe()
    data = examples(tmp_path, cfg)
    native, resized = sample(data, native=True), sample(data)
    for key in ("frames", "images"):
        for raw, actual in zip(
            getattr(native, key).unbind(1), getattr(resized, key).unbind(1), strict=True
        ):
            views = raw.permute(0, 3, 1, 2)
            before = views.clone()
            expected = (
                torch.nn.functional.interpolate(
                    views.float(), size=cfg.input_resize_hw, mode="bicubic", align_corners=False
                )
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
            assert torch.equal(resize_frames(views, cfg.input_resize_hw), expected)
            assert torch.equal(views, before)
            ready = actual.permute(0, 3, 1, 2)
            assert torch.equal(ready, expected)
            assert resize_frames(ready, cfg.input_resize_hw) is ready
    demo = data.groups["Clean"]["lift_pot"][0]
    with pytest.raises(ValueError, match="unexpected source dimensions"):
        demo.window(replace(cfg, source_hw=(63, 64)), data.normalizer, 0, 47)


def test_routes_and_losses(tiny_qwen, tmp_path):
    cfg = recipe()
    window = sample(examples(tmp_path, cfg))
    model = tiny_training(tiny_qwen, tmp_path, cfg)
    interface = model.model.qwen_vl_interface
    _, terms = rollout(interface, window)
    expected = torch.stack([term * (1.5 if camera else 1) for camera, term in terms]).sum() / 5
    result = model([window])
    assert result["valid_points"].item() == 5 and torch.equal(result["gaze_loss"], expected)
    error = (result["predictions"] - torch.from_numpy(window.actions)).abs()
    assert torch.equal(result["action_loss"], error[torch.from_numpy(window.action_mask)].mean())
    assert torch.equal(result["loss"], result["action_loss"] + 0.1 * expected)
    result["gaze_loss"].backward()
    grads = [name for name, p in model.named_parameters() if p.grad is not None]
    assert all(".loop.predictor." in k or ("blocks.1." in k and "lora_" in k) for k in grads)
    assert any(
        "lora_" in name and p.grad is not None and p.grad.abs().sum() > 0
        for name, p in model.named_parameters()
    )
    assert any(p.grad.abs().sum() > 0 for p in interface.loop.predictor.parameters())
    model.zero_grad(set_to_none=True)
    result["action_loss"].backward()
    stem = interface.model.model.visual.patch_embed.proj.weight.grad
    assert all(part.abs().sum() > 0 for part in stem.unbind(2))
    assert all(p.grad is None for p in interface.loop.predictor.parameters())


def test_empty_step_and_release(tiny_qwen, tmp_path):
    from safetensors import safe_open

    cfg = recipe()
    data = examples(tmp_path, cfg)
    w = sample(data)
    base = tiny_qwen[0]
    base.config.tie_word_embeddings = base.config.text_config.tie_word_embeddings = True
    base.tie_weights()
    model = tiny_training(tiny_qwen, tmp_path, cfg)
    opt = model.optimizer()
    groups = {g["name"]: g for g in opt.param_groups}
    assert len(groups) == 9
    assert all(
        g["lr"] == pytest.approx(1.5e-4 if name == "action_model" else 1e-5)
        for name, g in groups.items()
    )
    update(model, opt, [w], cfg, 0)

    def snapshot(name):
        return [p.detach().clone() for p in groups[name]["params"]]

    before = {
        k: snapshot(k) for k in ("predictor", "stem_position", "language_model", "action_model")
    }
    empty = replace(w, label_mask=np.zeros_like(w.label_mask))
    metrics = update(model, opt, [empty], cfg, 1)
    assert metrics["valid_points"] == metrics["gaze_loss"] == 0
    for key, params in before.items():
        same = all(torch.equal(a, b) for a, b in zip(params, groups[key]["params"], strict=True))
        assert same == (key == "predictor")
    assert groups["predictor"]["lr"] == 0
    disabled = replace(cfg, gaze_loss_weight=0.0)
    model.config = disabled
    update(model, opt, [w], disabled, 1)
    assert all(
        torch.equal(a, b) for a, b in zip(before["predictor"], snapshot("predictor"), strict=True)
    )
    model.config = cfg
    update(model, opt, [w], cfg, 2)
    assert groups["predictor"]["lr"] == cfg.learning_rate("predictor", 2)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(before["predictor"], snapshot("predictor"), strict=True)
    )

    out = tmp_path / "policy"
    export_policy(model, data.statistics, out, export_dtype="float32")
    assert all(str(tmp_path) not in p.read_text() for p in out.glob("*.json"))
    interface = model.model.qwen_vl_interface
    with safe_open(out / "policy.safetensors", framework="pt") as f:
        base = interface.model.config
        assert (LM_HEAD not in set(f.keys())) == bool(
            base.tie_word_embeddings or base.text_config.tie_word_embeddings
        )
    direct = OculaVLAPolicy(model.eval().model, data.normalizer, source_hw=cfg.source_hw)
    restored = OculaVLAPolicy.from_pretrained(out, local_files_only=True)
    for policy in (direct, restored):
        policy.reset(w.languages[0])
    for tick, images in enumerate(sample(data, native=True).frames.unbind(1)):
        np.testing.assert_array_equal(
            direct.step(images.numpy(), tick * 9), restored.step(images.numpy(), tick * 9)
        )
        np.testing.assert_array_equal(direct.action_chunk, restored.action_chunk)
        np.testing.assert_array_equal(direct.fixations, restored.fixations)


def test_training_resume(tiny_qwen, tmp_path):
    cfg = recipe()
    data = examples(tmp_path, cfg)
    base, processor = tiny_qwen
    first = tiny_training((deepcopy(base), processor), tmp_path, cfg)
    full = deepcopy(first)
    train(full, data, tmp_path / "full")
    out = tmp_path / "resume"
    train(first, data, out, stop_after=1)
    runtime = replace(
        cfg,
        prefetch_factor=1,
        action_vision_checkpointing=False,
        gaze_vision_checkpointing=False,
        language_checkpointing=False,
    )
    second = initialize(base, processor, "tiny", tmp_path / "EXPORTS.json", runtime)
    train(second, data, out, resume=True)
    assert (out / "policy" / "policy_config.json").is_file()
    (out / "policy").rename(out / "first_export")
    train(second, data, out, resume=True)
    assert (out / "policy" / "policy_config.json").is_file()
    with pytest.raises(ValueError, match="resume changed"):
        second.config = replace(cfg, seed=48)
        train(second, data, out, resume=True)
    for key, tensor in full.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[key]), key


@pytest.mark.parametrize("action_ckpt", [False, True])
@pytest.mark.parametrize("gaze_ckpt", [False, True])
@pytest.mark.parametrize("language_ckpt", [False, True])
def test_autocast_backward(tiny_qwen, tmp_path, action_ckpt, gaze_ckpt, language_ckpt):
    cfg = recipe(
        action_vision_checkpointing=action_ckpt,
        gaze_vision_checkpointing=gaze_ckpt,
        language_checkpointing=language_ckpt,
    )
    window = sample(examples(tmp_path, cfg))
    model = tiny_training(tiny_qwen, tmp_path, cfg)
    visual = model.model.qwen_vl_interface.model.model.visual
    seen = []

    def record(module, inputs, output):
        seen.append(output.dtype)

    hook = visual.blocks[1].attn.qkv.register_forward_hook(record)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            loss = model([window])["loss"]
        loss.backward()
    finally:
        hook.remove()
    assert torch.bfloat16 in seen
    for p in (visual.pos_embed.weight, visual.patch_embed.proj.weight):
        assert p.grad is not None and p.grad.dtype == torch.float32
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_hf_schedule():
    from transformers import get_scheduler

    cfg = CoTrainingConfig()
    names = (
        "stem_position",
        "language_model",
        "vision_base_prefix",
        "vision_base_late",
        "vision_mergers",
        "vision_lora_pretrained",
        "vision_lora_other",
        "predictor",
        "action_model",
    )
    groups = [
        dict(
            params=[torch.nn.Parameter(torch.zeros(()))],
            lr=cfg.action_lr if name == "action_model" else cfg.base_lr,
        )
        for name in names
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.base_lr)
    scheduler = get_scheduler(
        "cosine_with_min_lr",
        optimizer=opt,
        num_warmup_steps=cfg.num_warmup_steps,
        num_training_steps=cfg.max_train_steps,
        scheduler_specific_kwargs={"min_lr": cfg.min_lr},
    )
    opt.step()
    for step in range(cfg.max_train_steps + 1):
        assert scheduler.get_last_lr() == [cfg.learning_rate(name, step) for name in names], step
        if step < cfg.max_train_steps:
            scheduler.step()


def test_default_release_and_base_metadata(tiny_qwen, tmp_path):
    from safetensors.torch import load_file

    cfg = recipe()
    data = examples(tmp_path, cfg)
    w = sample(data)
    model = tiny_training(tiny_qwen, tmp_path, cfg)
    out = tmp_path / "bf16"
    export_policy(model, data.statistics, out)
    assert out.stat().st_mode & 0o777 == 0o755
    for path in out.rglob("*"):
        assert path.stat().st_mode & 0o777 == (0o755 if path.is_dir() else 0o644)
    state = load_file(out / "policy.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in state.values() if t.is_floating_point())
    assert all(p.dtype == torch.float32 for p in model.parameters())
    spec = json.loads((out / "policy_config.json").read_text())["framework"]["ocula"]
    assert spec["dtype"] == "bfloat16"
    assert spec["base_model"] is None and spec["base_revision"] is None
    restored = OculaVLAPolicy.from_pretrained(out, local_files_only=True)
    reduced = deepcopy(model.model).bfloat16()
    reduced.qwen_vl_interface.loop.predictor.float()
    assert all(
        p.dtype == torch.float32
        for p in restored.model.qwen_vl_interface.loop.predictor.parameters()
    )
    direct = OculaVLAPolicy(reduced, data.normalizer, source_hw=cfg.source_hw)
    for policy in (direct, restored):
        policy.reset(w.languages[0])
    for i, frames in enumerate(sample(data, native=True).frames.unbind(1)):
        np.testing.assert_array_equal(
            direct.step(frames.numpy(), i * 9), restored.step(frames.numpy(), i * 9)
        )
        np.testing.assert_array_equal(direct.action_chunk, restored.action_chunk)
        np.testing.assert_array_equal(direct.fixations, restored.fixations)
    identifier = "Qwen/Qwen3-VL-4B-Instruct"
    custom = tmp_path / "custom"
    export_policy(model, data.statistics, custom, base_model_id=identifier, base_revision="custom")
    spec = json.loads((custom / "policy_config.json").read_text())["framework"]["ocula"]
    assert (spec["base_model"], spec["base_revision"]) == (identifier, "custom")
    OculaVLAPolicy.from_pretrained(custom, local_files_only=True)


def test_archived_action_bounds(tmp_path):
    cfg = recipe(action_norm_mode="min_max")
    original = examples(tmp_path, cfg)
    path = tmp_path / "demo.json"
    data = json.loads(path.read_text())
    rows = np.zeros((19, 14), dtype=np.float32)
    rows[0, :2] = (-1000, 1000)
    pq.write_table(pa.table(dict(action=rows.tolist())), tmp_path / "archived.parquet")
    data["episodes"].append(
        dict(
            data["episodes"][0],
            episode_index=10,
            videos={},
            complete_camera_parent=False,
            parquet="archived.parquet",
        )
    )
    path.write_text(json.dumps(data))
    archive = Demonstrations(path, cfg)
    assert archive.normalizer.low[0] == -1000 and archive.normalizer.high[1] == 1000
    assert len(archive.groups["Clean"]["lift_pot"]) == len(original.groups["Clean"]["lift_pot"])
    trimmed = Demonstrations(path, recipe())
    assert trimmed.normalizer.low[0] > -1000 and trimmed.normalizer.high[1] < 1000


def test_async_steps_and_parameters(tiny_qwen, tmp_path):
    from functools import partial

    from ocula.robotics.data import step_batches

    cfg = recipe()
    data = examples(tmp_path, cfg)
    sample_step = partial(data.sample, rank=0, world=1)
    for step, prefetched in enumerate(step_batches(sample_step, 1, 3, 2, 1), 1):
        for a, b in zip(sample_step(step), prefetched, strict=True):
            assert a.languages == b.languages
            for key in (
                "frames",
                "images",
                "steps",
                "anchors",
                "labels",
                "label_mask",
                "actions",
                "action_mask",
            ):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    sync = tiny_training(tiny_qwen, tmp_path, cfg)
    asynchronous = deepcopy(sync)
    asynchronous.config = replace(cfg, num_workers=2, prefetch_factor=1)
    train(sync, data, tmp_path / "sync", stop_after=2)
    train(asynchronous, data, tmp_path / "prefetch", stop_after=2)
    for k, p in sync.named_parameters():
        assert torch.equal(p, asynchronous.get_parameter(k)), k


def test_unsharded_checkpoint_and_signature(tiny_qwen, tmp_path, monkeypatch):
    from torch.distributed.optim import ZeroRedundancyOptimizer

    def forbidden(*args, **kwargs):
        pytest.fail("optimizer consolidation called")

    monkeypatch.setattr(ZeroRedundancyOptimizer, "consolidate_state_dict", forbidden)
    cfg = recipe()
    data = examples(tmp_path, cfg)
    base, processor = tiny_qwen
    trained = tiny_training((deepcopy(base), processor), tmp_path, cfg)
    out = tmp_path / "resume_contract"
    train(trained, data, out, stop_after=1)
    state = torch.load(out / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    assert "optimizer" in state and "optimizer_prefix" not in state
    assert not list(out.glob("optim_step*"))
    with pytest.raises(ValueError, match="resume changed"):
        train(trained, data, out, resume=True, world=2)
    for options in (dict(base_lr=3e-5), dict(shard_optimizer_state=False)):
        trained.config = replace(cfg, **options)
        with pytest.raises(ValueError, match="resume changed"):
            train(trained, data, out, resume=True)
    trained.config = replace(cfg, shard_optimizer_state=False)
    other = tmp_path / "plain"
    train(trained, data, other, stop_after=1)
    with pytest.raises(ValueError, match="resume changed"):
        train(trained, data, other, resume=True, world=2)


@pytest.mark.parametrize(
    "options",
    [
        {"export_dtype": "float64"},
        {"base_revision": "unverified"},
    ],
)
def test_reject_export_before_training(tmp_path, options):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        train(None, None, out, **options)
    assert not out.exists()
