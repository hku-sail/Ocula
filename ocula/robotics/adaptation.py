"""Adapt next-fixation prediction through selected vision adapters."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ocula.models.geometry import SensorConfig
from ocula.models.lora import add_vision_lora, load_vision_lora, vision_lora_named_parameters
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import NATIVE_PAIR, REPEATED_SINGLE, FoveatedEncoder
from ocula.models.tower import FoveatedTower
from ocula.robotics.contracts import GAZE_STRIDE, export_pair
from ocula.robotics.data import step_batches
from ocula.rollout import AcquisitionLoop
from ocula.training.predictor import loop_from_checkpoint
from ocula.training.predictor_loss import c1_terms
from ocula.utils import StopRequest, any_rank, atomic_save, seeded, stable_key


@dataclass(frozen=True)
class AdaptationConfig:
    sensor_pixels: int = 65536
    alpha: float = 0.43
    input_resize_hw: tuple[int, int] = (960, 960)
    source_hw: tuple[int, int] = (720, 960)
    wrist_loss_weight: float = 1.5
    vision_blocks: tuple[int, ...] = tuple(range(9, 15))
    tap_blocks: tuple[int, ...] = (14, 8)
    steps: int = 3000
    global_batch: int = 16
    num_workers: int = 0
    clean_ratio: float = 0.5
    predictor_lr: float = 3e-5
    vision_lr: float = 3e-6
    calibration_lr: float = 1e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 300
    save_every: int = 150
    seed: int = 47
    rank: int = 32
    lora_alpha: int = 64

    def __post_init__(self):
        if (
            self.num_workers < 0
            or not 0 <= self.clean_ratio <= 1
            or min(self.steps, self.global_batch, self.save_every, self.eval_every) < 1
            or len(self.source_hw) != 2
            or len(self.input_resize_hw) != 2
            or min(*self.source_hw, *self.input_resize_hw) < 1
            or not all(
                math.isfinite(x) and x > 0
                for x in (
                    self.wrist_loss_weight,
                    self.predictor_lr,
                    self.calibration_lr,
                    self.vision_lr,
                    self.grad_clip,
                )
            )
        ):
            raise ValueError("invalid adaptation recipe")
        if (
            not self.vision_blocks
            or len(set(self.vision_blocks)) != len(self.vision_blocks)
            or not self.tap_blocks
            or min(*self.vision_blocks, *self.tap_blocks) < 0
            or max(self.vision_blocks) > max(self.tap_blocks)
        ):
            raise ValueError("invalid vision blocks or taps")

    def schedule(self, step):
        edge = max(1, math.ceil(self.steps * 0.1))
        end = self.steps - edge
        if step >= end and step >= edge:
            progress = (step - end) / max(edge - 1, 1)
            return (
                "calibration",
                0.0,
                self.calibration_lr * (0.55 + 0.45 * math.cos(math.pi * progress)),
            )
        return (
            ("warmup" if step < edge else "joint"),
            max(0.0, 0.5 * (1 - step / max(end - 1, 1))),
            self.predictor_lr,
        )


def initialize(backbone, identity, config, copy_dir=None, *, predictor_config=None):
    """Initialize fresh adapters and predictor, or load an optional internal Copy pair."""
    device = next(backbone.parameters()).device
    visual = backbone.model.visual
    sensor = SensorConfig(config.sensor_pixels, config.alpha)
    if max(config.tap_blocks) >= len(visual.blocks):
        raise ValueError("tap exceeds visual depth")
    if copy_dir is not None:
        meta = load_vision_lora(backbone, copy_dir / "vision_lora.pt", merge=False)
        if meta["base_identity"] != identity or meta["contract"].get("pair_input") != "copy_first":
            raise ValueError("optional Copy base or pair input mismatch")
    else:
        meta = dict(rank=config.rank, alpha=config.lora_alpha)
        add_vision_lora(backbone, **meta)
    tower = FoveatedTower(visual, gaze_blocks=config.vision_blocks).to(device)
    tower.checkpointing = True
    if copy_dir is not None:
        loop, _ = loop_from_checkpoint(
            copy_dir / "predictor.pt", backbone, tower, device=device, allow_repeated_single=True
        )
        enc = loop.encoder
        if (
            enc.weights_id != identity
            or enc.observation_unit != NATIVE_PAIR
            or enc.pair_input != "copy_first"
            or enc.tap_blocks != config.tap_blocks
            or loop.nominal_dt != 0.6
            or loop.decode_mode != "greedy"
            or loop.initial_read != "centre_warp"
            or enc.sensor.alpha != sensor.alpha
            or enc.sensor.radius != sensor.radius
        ):
            raise ValueError("incompatible optional Copy predictor contract")
        enc.observation_unit = REPEATED_SINGLE
        enc.sensor = sensor
    else:
        encoder = FoveatedEncoder(
            backbone,
            tower,
            sensor,
            weights_id=identity,
            tap_blocks=config.tap_blocks,
            observation_unit=REPEATED_SINGLE,
            pair_input="copy_first",
        )
        dim = visual.config.hidden_size * len(config.tap_blocks)
        predictor = GazePredictor(predictor_config or GazePredictorConfig(feature_dim=dim)).to(
            device
        )
        loop = AcquisitionLoop(predictor, encoder, nominal_dt=0.6, initial_read="centre_warp")
    return GazeAdaptation(loop, meta, config)


def global_mean_and_count(numerator, denominator):
    """Reduce one or more losses together, compensating for DDP gradient averaging."""
    if dist.is_initialized():
        total = torch.stack((numerator.detach().float(), denominator.detach().float()))
        dist.all_reduce(total)
        local = numerator * dist.get_world_size()
        numerator = total[0] + (local - local.detach())
        denominator = total[1]
    return numerator / denominator.masked_fill(denominator == 0, 1), denominator


def global_mean(numerator, denominator):
    return global_mean_and_count(numerator, denominator)[0]


def gaze_term(predictor, out, point):
    distribution = predictor.position_distribution(out)
    route, coordinate = c1_terms(predictor, distribution, point, sigma=0.25, routing="gaussian")
    return route + coordinate


def camera_rollout(loop, frames, targets, *, forcing, generator, joint, source_hw):
    """A label at k+1 supervises only the decision taken from frame k."""
    state = loop.initial_state()
    predictor = loop.predictor
    terms, distances = [], []
    stamps = [i * GAZE_STRIDE / 15 for i in range(len(frames))]
    scale = torch.tensor(source_hw[::-1], dtype=torch.float64)
    for i, (frame, point) in enumerate(zip(frames[:-1], targets, strict=True)):
        fixation = state.fixation.detach().cpu()
        layout = loop.encoder.layout(tuple(frame.shape[-2:]), fixation, True)
        with torch.set_grad_enabled(joint and torch.is_grad_enabled()):
            prepared = loop.encoder.prepare_frames([frame], [layout], [fixation])
            obs = loop.encoder.encode_prepared(prepared, reader_outputs=False)[0]
        out, memory, visits = loop.absorb(obs, state, stamps, i)
        draw = torch.rand((), generator=generator).item()
        action = predictor.decide(out, state)
        if point is not None:
            terms.append(gaze_term(predictor, out, point))
            if not torch.is_grad_enabled():
                diff = action.fixation.detach().cpu().double() - torch.tensor(
                    point, dtype=torch.float64
                )
                distances.append((diff * scale).norm())
            if draw < forcing:
                action = predictor.decide(out, state, target=point)
        state = predictor.advance(state, action, memory, visits)
    return torch.stack(terms), distances


class GazeAdaptation(nn.Module):
    """Register only the predictor and the trainable adapter subset with DDP."""

    def __init__(self, loop, meta, config):
        super().__init__()
        self.loop = loop
        self.meta = meta
        self.config = config
        loop.encoder.model.eval().requires_grad_(False)
        loop.encoder.tower.requires_grad_(False)
        loop.predictor.requires_grad_(True)
        selected = []
        active_blocks = set()
        for name, param in vision_lora_named_parameters(loop.encoder.model):
            parts = name.split(".")
            if parts[0] == "blocks" and int(parts[1]) in config.vision_blocks:
                selected.append(param.requires_grad_(True))
                active_blocks.add(int(parts[1]))
        if active_blocks != set(config.vision_blocks):
            raise ValueError("incomplete adapter coverage")
        self.adapters = nn.ParameterList(selected)

    def forward(self, batch, step):
        phase, forcing, _ = self.config.schedule(step)
        losses, weights = [], []
        for window in batch:
            for name, frames, targets in window.views(self.config):
                rng = torch.Generator().manual_seed(
                    seeded(self.config.seed, step, window.ordinal, window.episode.parent, name)
                )
                terms, _ = camera_rollout(
                    self.loop,
                    frames,
                    targets,
                    forcing=forcing,
                    generator=rng,
                    joint=phase == "joint",
                    source_hw=self.config.source_hw,
                )
                weight = 1.0 if name == "cam_high" else self.config.wrist_loss_weight
                losses.append(terms.sum() * weight)
                weights.append(terms.new_full(terms.shape, weight))
        return global_mean(torch.stack(losses).sum(), torch.cat(weights).sum())

    def optimizer(self):
        cfg = self.config
        return torch.optim.AdamW(
            [
                dict(
                    name="predictor", params=self.loop.predictor.parameters(), lr=cfg.predictor_lr
                ),
                dict(name="vision", params=self.adapters.parameters(), lr=cfg.vision_lr),
                dict(name="calibration", params=[], lr=cfg.calibration_lr),
            ],
            weight_decay=cfg.weight_decay,
        )

    def schedule(self, optimizer, step):
        # Move the same parameters between phases without losing their Adam moments.
        phase, _, rate = self.config.schedule(step)
        predictor, vision, calibration = optimizer.param_groups
        active, inactive = (
            (calibration, predictor) if phase == "calibration" else (predictor, calibration)
        )
        active["params"] = list(self.loop.predictor.parameters())
        inactive["params"] = []
        active["lr"] = rate
        vision["lr"] = self.config.vision_lr if phase == "joint" else 0.0

    def export(self, out, step, tag):
        transfer = dict(
            input_resize_hw=list(self.config.input_resize_hw),
            vision_blocks=list(self.config.vision_blocks),
        )
        export_pair(self.loop, self.meta, transfer, out, step=step, tag=tag)


@torch.no_grad()
def evaluate(model, dataset, rank, world):
    """Mean of per-suite pixel distances, aggregated over valid camera targets."""
    predictor = model.loop.predictor
    previous = predictor.training
    predictor.eval()
    try:
        return _validation_score(model, dataset, rank, world)
    finally:
        predictor.train(previous)


def _validation_score(model, dataset, rank, world):
    scores = []
    for windows in dataset.validation.values():
        if not windows:
            continue
        totals = torch.zeros(2, dtype=torch.float64, device=model.loop.predictor.device)
        for window in windows[rank::world]:
            for _, frames, targets in window.views(model.config):
                _, distances = camera_rollout(
                    model.loop,
                    frames,
                    targets,
                    forcing=0.0,
                    generator=torch.Generator(),
                    joint=False,
                    source_hw=model.config.source_hw,
                )
                if not distances:
                    continue
                totals[0] += sum(distances).item()
                totals[1] += len(distances)
        if world > 1:
            dist.all_reduce(totals)
        if totals[1].item() == 0:
            raise ValueError("validation suite has no valid gaze points")
        scores.append(round((totals[0] / totals[1]).item(), 2))
    if not scores:
        raise ValueError("best export requires labeled validation windows")
    return round(sum(scores) / len(scores), 2)


def train(model, dataset, out: Path, *, resume=False, rank=0, world=1, stop_after=None):
    cfg = model.config
    if cfg.global_batch % world:
        raise ValueError("global batch must divide evenly across ranks")
    recipe = asdict(cfg)
    recipe.pop("num_workers")
    signature = stable_key(recipe, dataset.identity, model.loop.contract(), world)
    optimizer = model.optimizer()
    start, best = 0, math.inf

    def save(step, evaluated):
        if rank == 0:
            atomic_save(
                dict(
                    step=step,
                    signature=signature,
                    best=best,
                    evaluated=evaluated,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                ),
                out / "last.pt",
            )

    def validate(step):
        nonlocal best
        score = evaluate(model, dataset, rank, world)
        if score < best:
            best = score
            if rank == 0:
                model.export(out, step, "best")
        if rank == 0 and step == cfg.steps:
            model.export(out, step, "final")

    if resume:
        saved = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
        if saved["signature"] != signature:
            raise ValueError("resume changed the dataset, recipe or base")
        start, best = saved["step"], saved["best"]
        model.load_state_dict(saved["model"])
        model.schedule(optimizer, start - 1)
        optimizer.load_state_dict(saved["optimizer"])
        if not saved["evaluated"] and (start % cfg.eval_every == 0 or start == cfg.steps):
            validate(start)
            save(start, True)
    else:
        validate(0)
    parallel = DistributedDataParallel(model, find_unused_parameters=True) if world > 1 else model
    end = min(cfg.steps, stop_after or cfg.steps)
    sample = partial(dataset.batch, config=cfg, rank=rank, world=world)
    with StopRequest() as stop:
        for step, batch in enumerate(step_batches(sample, start, end, cfg.num_workers), start):
            model.schedule(optimizer, step)
            optimizer.zero_grad(set_to_none=True)
            loss = parallel(batch, step)
            loss.backward()
            for group in (model.loop.predictor, model.adapters):
                nn.utils.clip_grad_norm_(group.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            done = step + 1
            stopping = any_rank(stop.requested, model.loop.predictor.device)
            evaluated = not stopping and (done % cfg.eval_every == 0 or done == cfg.steps)
            if evaluated:
                validate(done)
            if rank == 0 and (done % 25 == 0 or done == end):
                print(f"step={done} gaze={loss.item():.6g} best_px={best:g}", flush=True)
            if stopping or done % cfg.save_every == 0 or done == end:
                save(done, evaluated)
            if stopping:
                break
    return best
