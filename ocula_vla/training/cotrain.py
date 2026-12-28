"""Co-train closed-loop gaze prediction and full-backbone action regression."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ocula.models.lora import load_vision_lora, vision_lora_named_parameters
from ocula.models.tower import FoveatedTower
from ocula.robotics.adaptation import gaze_term, global_mean, global_mean_and_count
from ocula.robotics.contracts import CAMERAS, resolve_export_pair
from ocula.robotics.data import step_batches
from ocula.training.predictor import loop_from_checkpoint
from ocula.utils import StopRequest, any_rank, atomic_json, file_hash, stable_key
from ocula_vla.model.interface import OculaVLA, OculaVLAInterface
from ocula_vla.model.loading import EMBEDDING, LM_HEAD
from ocula_vla.normalization import ActionNormalizer
from ocula_vla.training.data import Window


@dataclass(frozen=True)
class CoTrainingConfig:
    action_norm_mode: str = "q99"
    action_anchors_per_window: int = 2
    source_hw: tuple[int, int] = (720, 960)
    input_resize_hw: tuple[int, int] = (960, 960)
    per_device_batch_size: int = 8
    max_train_steps: int = 112500
    num_warmup_steps: int = 3750
    save_interval: int = 7500
    last_interval: int = 1500
    base_lr: float = 1e-5
    action_lr: float = 1.5e-4
    min_lr: float = 5e-7
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 1e-8
    max_grad_norm: float = 1.0
    gaze_loss_weight: float = 0.1
    wrist_gaze_weight: float = 1.5
    action_vision_checkpointing: bool = True
    gaze_vision_checkpointing: bool = True
    shard_optimizer_state: bool = True
    num_workers: int = 8
    prefetch_factor: int = 3
    language_checkpointing: bool = True
    seed: int = 47

    def __post_init__(self):
        if (
            self.action_norm_mode not in ("q99", "min_max")
            or self.num_workers < 0
            or (self.num_workers and self.prefetch_factor < 1)
            or len(self.source_hw) != 2
            or len(self.input_resize_hw) != 2
            or min(
                *self.source_hw,
                *self.input_resize_hw,
                self.action_anchors_per_window,
                self.per_device_batch_size,
                self.save_interval,
                self.last_interval,
            )
            < 1
        ):
            raise ValueError("unsupported policy data contract")
        if (
            not 0 <= self.num_warmup_steps < self.max_train_steps
            or not 0 <= self.min_lr <= min(self.base_lr, self.action_lr)
            or not all(
                math.isfinite(x) and x > 0
                for x in (self.wrist_gaze_weight, self.base_lr, self.action_lr, self.max_grad_norm)
            )
            or not math.isfinite(self.gaze_loss_weight)
            or self.gaze_loss_weight < 0
        ):
            raise ValueError("invalid training recipe")

    def learning_rate(self, name, step):
        peak = self.action_lr if name == "action_model" else self.base_lr
        warm = self.num_warmup_steps
        if step < warm:
            return peak * (step / warm)
        fraction = (step - warm) / (self.max_train_steps - warm)
        minimum = self.min_lr / self.base_lr
        cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
        return peak * (cosine * (1 - minimum) + minimum)


def initialize(backbone, processor, identity, exports, config, *, tag="best"):
    """Validate the pair at its recorded precision, then train with FP32 master weights."""
    reader, checkpoint, transfer = resolve_export_pair(exports, tag)
    device = next(backbone.parameters()).device
    blocks = transfer["vision_blocks"]
    if tuple(transfer["input_resize_hw"]) != config.input_resize_hw:
        raise ValueError("input resize differs from gaze adaptation")
    meta = load_vision_lora(backbone, reader, merge=False)
    adapted = {
        int(k.split(".")[1])
        for k, _ in vision_lora_named_parameters(backbone)
        if k.startswith("blocks.")
    }
    if not set(blocks) <= adapted:
        raise ValueError("missing vision adapter in gaze export")
    tower = FoveatedTower(
        backbone.model.visual,
        live_stem=True,
        gaze_blocks=blocks,
        checkpointing=config.action_vision_checkpointing,
        gaze_checkpointing=config.gaze_vision_checkpointing,
    ).to(device)
    loop, _ = loop_from_checkpoint(
        checkpoint, backbone, tower, device=device, allow_repeated_single=True
    )
    if (
        loop.encoder.weights_id != identity
        or not blocks
        or len(set(blocks)) != len(blocks)
        or max(blocks) > max(loop.encoder.tap_blocks)
        or loop.initial_read != "centre_warp"
    ):
        raise ValueError("incompatible gaze export base, reset or vision blocks")
    interface = OculaVLAInterface(loop, processor, config.input_resize_hw)
    model = OculaVLA(interface).to(device=device, dtype=torch.float32)
    backbone.model.visual.requires_grad_(True)
    language = backbone.model.language_model
    language.requires_grad_(True)
    backbone.lm_head.requires_grad_(False)
    loop.predictor.requires_grad_(True)
    if config.language_checkpointing:
        language.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        language.gradient_checkpointing_disable()
    lora = dict(rank=meta["rank"], alpha=meta["alpha"])
    targets = meta["contract"].get("vision_lora", {}).get("targets")
    if targets:
        lora["targets"] = targets
    return CoTraining(
        model,
        config,
        processor,
        transfer,
        lora,
        stable_key(file_hash(reader), file_hash(checkpoint)),
    ).train()


def rollout(interface, window: Window):
    """Predict tick t+1 from tick t. Never feed a label into the recurrent state."""
    predictor = interface.loop.predictor
    states = tuple(interface.loop.initial_state() for _ in CAMERAS)
    mask = window.label_mask
    last = int(window.slots.max())
    if last < 0 or last >= len(window.steps) or np.any(window.slots < 0):
        raise ValueError("anchor outside causal history")
    supervised = bool(mask[:, 1:].any())
    if supervised:
        last = max(last, int(np.flatnonzero(mask.any(0))[-1]) - 1)
    path = [[state.fixation.detach().cpu() for state in states]]
    terms = []
    with torch.set_grad_enabled(torch.is_grad_enabled() and supervised):
        for tick in range(last + 1):
            obs = interface.read(
                window.frames[:, tick], path[-1], reader_outputs=False, gradient_scope="gaze"
            )
            # Separate camera graphs preserve gradient accumulation order.
            updated = []
            with torch.autocast(predictor.device.type, enabled=False):
                for camera, (view, state) in enumerate(zip(obs, states, strict=True)):
                    out, memory, visits = predictor(
                        view, state, dt=0.6 if tick else 0.0, horizon=0.6, elapsed=tick * 0.6
                    )
                    with torch.no_grad():
                        action = predictor.decide(out, state)
                    updated.append(predictor.advance(state, action, memory, visits))
                    if tick + 1 < len(window.steps) and mask[camera, tick + 1]:
                        point = window.labels[camera, tick + 1].tolist()
                        terms.append((camera, gaze_term(predictor, out, point)))
            states = tuple(updated)
            path.append([s.fixation.detach().cpu() for s in states])
    # At a tick use the incoming fixation. Between ticks use its prediction.
    points = [
        path[slot + int(row != window.steps[slot])]
        for row, slot in zip(window.anchors, window.slots, strict=True)
    ]
    return points, terms


def parameter_group(name, blocks, last_tap):
    if name.startswith("action_model."):
        return "action_model"
    if ".loop.predictor." in name:
        return "predictor"
    if ".language_model." in name:
        return "language_model"
    if ".patch_embed." in name or ".pos_embed." in name:
        return "stem_position"
    if "merger" in name:
        return "vision_mergers"
    if ".blocks." not in name:
        raise ValueError(f"unclassified trainable parameter {name}")
    index = int(name.split(".blocks.")[1].split(".")[0])
    if "lora_" in name:
        return "vision_lora_pretrained" if index in blocks else "vision_lora_other"
    return "vision_base_late" if index > last_tap else "vision_base_prefix"


class CoTraining(nn.Module):
    def __init__(self, model, config, processor, transfer, lora, pair_id):
        super().__init__()
        self.model = model
        self.config = config
        self.processor = processor
        self.transfer = transfer
        self.lora = lora
        self.pair_id = pair_id

    def train(self, mode=True):
        super().train(mode)
        self.model.qwen_vl_interface.model.model.visual.eval()
        return self

    def optimizer(self, world=1):
        cfg = self.config
        encoder = self.model.qwen_vl_interface.loop.encoder
        groups = defaultdict(list)
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                key = parameter_group(name, encoder.tower.gaze_blocks, max(encoder.tap_blocks))
                groups[key].append(p)
        named = [
            dict(name=k, params=params, lr=cfg.learning_rate(k, 0)) for k, params in groups.items()
        ]
        defaults = dict(
            lr=cfg.base_lr, betas=cfg.betas, weight_decay=cfg.weight_decay, foreach=False
        )
        if world > 1 and cfg.shard_optimizer_state:
            from torch.distributed.optim import ZeroRedundancyOptimizer

            # Supply all named groups at construction so the bucket layout is built once.
            return ZeroRedundancyOptimizer(
                named, optimizer_class=torch.optim.AdamW, parameters_as_bucket_view=True, **defaults
            )
        return torch.optim.AdamW(named, **defaults)

    def forward(self, batch):
        interface = self.model.qwen_vl_interface
        predictor = interface.loop.predictor
        device = predictor.device
        queries, terms, weights = [], [], []
        for window in batch:
            # Scope casts per window to keep detached reads out of subsequent graphs.
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" or torch.is_autocast_enabled(device.type),
                cache_enabled=False,
            ):
                points, losses = rollout(interface, window)
                for camera, term in losses:
                    terms.append(term)
                    weights.append(self.config.wrist_gaze_weight if camera else 1.0)
                for i, (gaze, language) in enumerate(zip(points, window.languages, strict=True)):
                    obs = interface.read(
                        window.images[:, i],
                        gaze,
                        reader_outputs=True,
                        gradient_scope="full",
                        taps=False,
                    )
                    queries.append(interface.action_queries(obs, language))
        with torch.autocast(device.type, enabled=False):
            predictions = self.model.action_model(torch.stack(queries).float()).float()
        target = torch.as_tensor(np.concatenate([w.actions for w in batch]), device=device)
        mask = torch.as_tensor(np.concatenate([w.action_mask for w in batch]), device=device)
        action_sum = (predictions - target).abs()[mask].sum()
        # Even ranks without labels participate in the same predictor reduction.
        zero = sum(p.float().sum() * 0 for p in predictor.parameters())
        weight = predictions.new_tensor(weights)
        gaze_sum = (torch.stack(terms) * weight).sum() + zero if terms else zero
        count = weight.new_tensor(weight.numel())
        # Keep the roots independent for single-loss backward.
        action_loss = global_mean(action_sum, mask.sum())
        gaze_loss, count = global_mean_and_count(gaze_sum, count)
        return dict(
            loss=action_loss + self.config.gaze_loss_weight * gaze_loss,
            action_loss=action_loss,
            gaze_loss=gaze_loss,
            valid_points=count,
            predictions=predictions,
        )


def update(model, optimizer, batch, config, step):
    """One optimizer step. A zero LR preserves weights even with nonzero Adam moments."""
    optimizer.zero_grad(set_to_none=True)
    result = model(batch)
    freeze = result["valid_points"].item() == 0 or config.gaze_loss_weight == 0
    for group in optimizer.param_groups:
        name = group["name"]
        group["lr"] = 0.0 if freeze and name == "predictor" else config.learning_rate(name, step)
    result["loss"].backward()
    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return {k: v.detach() for k, v in result.items() if k != "predictions"}


def validate_export(export_dtype, base_model_id, base_revision):
    if export_dtype not in ("bfloat16", "float32"):
        raise ValueError("invalid export dtype")
    if base_revision is not None and base_model_id is None:
        raise ValueError("base_revision requires base_model_id")


def export_policy(
    model: CoTraining,
    statistics,
    out,
    *,
    export_dtype: str = "bfloat16",
    base_model_id: str | None = None,
    base_revision: str | None = None,
):
    """Export without changing master weights."""
    from tempfile import TemporaryDirectory

    from safetensors.torch import save_file

    validate_export(export_dtype, base_model_id, base_revision)
    dtype = getattr(torch, export_dtype)
    cfg = model.config
    ActionNormalizer.from_statistics(statistics, cfg.action_norm_mode)
    interface = model.model.qwen_vl_interface
    contract = interface.loop.contract()
    enc = contract["encoder"]
    enc.pop("vision_lora_id", None)
    enc["dtype"] = str(dtype)
    spec = dict(
        base_model=base_model_id,
        base_revision=base_revision,
        contract=contract,
        source_hw=list(cfg.source_hw),
        robotics_transfer=model.transfer,
        dtype=export_dtype,
        action_norm_mode=cfg.action_norm_mode,
        vision_lora=model.lora,
    )
    state = model.model.state_dict()
    base = interface.model.config
    if base.tie_word_embeddings or base.text_config.tie_word_embeddings:
        if not torch.equal(state[LM_HEAD], state[EMBEDDING]):
            raise ValueError("inconsistent shared word embeddings")
        state.pop(LM_HEAD)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".policy-") as temp:
        root = Path(temp)
        base.save_pretrained(root)
        model.processor.save_pretrained(root)
        atomic_json(statistics, root / "dataset_statistics.json")
        atomic_json(
            dict(format="ocula_vla_v1", framework=dict(ocula=spec)), root / "policy_config.json"
        )
        save_file(
            {
                k: v.detach()
                .to(device="cpu", dtype=dtype if v.is_floating_point() else v.dtype)
                .contiguous()
                for k, v in state.items()
            },
            root / "policy.safetensors",
        )
        for path in root.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        root.chmod(0o755)
        root.rename(out)


def distributed_model(model):
    # Fixed Gloo buckets preserve FP32 summation order across restarts.
    return DistributedDataParallel(
        model, gradient_as_bucket_view=True, find_unused_parameters=dist.get_backend() == "gloo"
    )


def _write(state, path):
    try:
        torch.save(state, path)
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


@contextmanager
def _all_ranks(operation, device):
    """Propagate local I/O errors before the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if any_rank(error is not None, device):
        detail = str(error) if error is not None else "another rank failed"
        raise RuntimeError(f"{operation}: {detail}") from error


def _save_step(out, step, signature, model, optimizer, rank, sharded):
    last, temp = out / "last.pt", out / ".last.pt.tmp"
    prefix, suffix = f"optim_step{step}", f"_rank{rank}.pt"
    shard = out / (prefix + suffix)
    device = next(model.parameters()).device
    try:
        with _all_ranks("checkpoint write", device):
            if rank == 0:
                state = dict(signature=signature, model=model.state_dict(), step=step)
                if sharded:
                    state["optimizer_prefix"] = prefix
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        pending = pool.submit(_write, state, temp)
                        _write(optimizer.optim.state_dict(), shard)
                        pending.result()
                else:
                    state["optimizer"] = optimizer.state_dict()
                    _write(state, temp)
            elif sharded:
                _write(optimizer.optim.state_dict(), shard)
        with _all_ranks("checkpoint publication", device):
            if rank == 0:
                temp.replace(last)
    except BaseException:
        if rank == 0:
            with suppress(OSError):
                temp.unlink()
        raise
    # Only last.pt publishes a step. Retire old shards after every rank observes it.
    if sharded:
        for path in out.glob(f"optim_step*{suffix}"):
            number = path.name.removeprefix("optim_step").removesuffix(suffix)
            if number.isdecimal() and int(number) < step:
                with suppress(OSError):
                    path.unlink()


def _load_optimizer(saved, out, optimizer, rank, sharded, device):
    if not sharded:
        optimizer.load_state_dict(saved["optimizer"])
        return
    prefix = f"optim_step{saved['step']}"
    if saved["optimizer_prefix"] != prefix:
        raise ValueError("optimizer prefix does not match checkpoint step")
    with _all_ranks("optimizer load", device):
        path = out / f"{prefix}_rank{rank}.pt"
        shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        states = shard["state"].values()
        if states and max(int(v["step"]) for v in states) != saved["step"]:
            raise ValueError(f"optimizer step does not match checkpoint: {path.name}")
        optimizer.optim.load_state_dict(shard)


def train(
    model,
    dataset,
    out,
    *,
    resume=False,
    rank=0,
    world=1,
    stop_after=None,
    export_dtype="bfloat16",
    base_model_id=None,
    base_revision=None,
):
    """Sample by absolute step, including after restoring optimizer moments."""
    validate_export(export_dtype, base_model_id, base_revision)
    cfg = model.config
    sharded = world > 1 and cfg.shard_optimizer_state
    recipe = asdict(cfg)
    for name in (
        "num_workers",
        "prefetch_factor",
        "action_vision_checkpointing",
        "gaze_vision_checkpointing",
        "language_checkpointing",
    ):
        recipe.pop(name)
    out.mkdir(parents=True, exist_ok=True)
    signature = stable_key(recipe, model.pair_id, dataset.identity, world)
    last = out / "last.pt"
    start = 0
    if resume:
        saved = torch.load(last, map_location="cpu", weights_only=True, mmap=True)
        if saved["signature"] != signature:
            raise ValueError("resume changed the data, initialization or training recipe")
        model.load_state_dict(saved["model"])
    optimizer = model.optimizer(world=world)
    if resume:
        _load_optimizer(saved, out, optimizer, rank, sharded, next(model.parameters()).device)
        start = saved["step"]
        del saved
    if rank == 0:
        atomic_json(dataset.statistics, out / "dataset_statistics.json", mode=0o644)
        atomic_json(asdict(cfg), out / "recipe.json", mode=0o644)
    module = model.train()
    if world > 1:
        module = distributed_model(model)

    def publish(step):
        name = "policy" if step == cfg.max_train_steps else f"policy-{step}"
        path = out / name
        if not path.exists():
            export_policy(
                model,
                dataset.statistics,
                path,
                export_dtype=export_dtype,
                base_model_id=base_model_id,
                base_revision=base_revision,
            )

    # A job may have stopped between the atomic checkpoint and publication.
    if rank == 0 and start and (start % cfg.save_interval == 0 or start == cfg.max_train_steps):
        publish(start)
    end = min(stop_after, cfg.max_train_steps) if stop_after is not None else cfg.max_train_steps
    sample = partial(dataset.sample, rank=rank, world=world)
    batches = step_batches(sample, start, end, cfg.num_workers, cfg.prefetch_factor)
    with StopRequest() as stop:
        for step, batch in enumerate(batches, start):
            result = update(module, optimizer, batch, cfg, step)
            n = step + 1
            if rank == 0 and (n == 1 or n % 50 == 0):
                print(n, {k: v.item() for k, v in result.items()}, flush=True)
            release = n % cfg.save_interval == 0 or n == cfg.max_train_steps
            stopping = any_rank(stop.requested, next(model.parameters()).device)
            save = stopping or release or n % cfg.last_interval == 0 or n == end
            if save:
                _save_step(out, n, signature, model, optimizer, rank, sharded)
            if stopping:
                break
            if rank == 0 and release:
                publish(n)
