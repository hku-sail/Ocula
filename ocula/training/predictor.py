"""Train the recurrent gaze predictor on teacher labels through native pairs (predictor_loss.py).

A visit reads a window of `episode_frames` observations, each two consecutive frames, through the
frozen encoder and fits every labelled decision to its point, or with `candidate_objective`
ranked_set to its ranked candidate set. The history is the student's own, teacher-forced with
probability `pair_teacher_forcing`. With `hflip` a visit reads its clip and labels mirrored
left-right. The Reader's language model is loaded with the tower but never run (reader_outputs
is off): training never sees a question.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import torch

from ocula.data.acquisition import (
    Clip,
    clock_contract,
    load_acquisition_manifest,
    load_acquisition_window,
)
from ocula.data.labels import GazeLabel, load_labels
from ocula.data.pairs import pair_clip_drop_tail, pair_window_starts
from ocula.data.samplers import DomainBalancedSampler
from ocula.models.geometry import SensorConfig
from ocula.models.lora import adapter_reads, load_vision_lora
from ocula.models.predictor import HEAD_MODULES, GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import (
    NATIVE_PAIR,
    FoveatedEncoder,
    load_qwen3,
    weights_identity,
)
from ocula.models.tower import FoveatedTower
from ocula.rollout import DECODE_MODES, INITIAL_READS, AcquisitionLoop
from ocula.training.predictor_eval import (
    PredictorDev,
    evaluate_predictor_dev,
    load_predictor_dev,
)
from ocula.training.predictor_loss import (
    ROUTING_TARGETS,
    load_candidates,
    mirror_candidates,
    pair_episode,
)
from ocula.utils import (
    StopRequest,
    any_rank,
    atomic_json,
    atomic_save,
    average_gradients,
    capture_rng,
    distributed_run,
    gather,
    max_over_ranks,
    record_run_config,
    restore_rng,
    seed_everything,
    seeded,
    wandb_log,
    wandb_run,
)

if TYPE_CHECKING:
    from transformers import Qwen3VLForConditionalGeneration

CHECKPOINT_KIND = "ocula_predictor_v1"
WINDOW_CYCLE_VERSION = "window_cycle_v1"


@dataclass
class PredictorConfig:
    """Everything a predictor run depends on."""

    manifest: str
    weights: str
    media_root: str | None = None
    labels: str | None = None  # teacher labels (JSONL, data/labels.py)
    sources: tuple[str, ...] = ()  # restrict to these sources; empty keeps all
    seed: int = 47
    steps: int = 5000
    batch_videos: int = 16
    sensor: SensorConfig = field(default_factory=SensorConfig)  # geometry.py
    vision_lora: str | None = None  # frozen vision adapter, SHA bound into encoder identity
    candidates: str | None = None  # ranked candidates (JSONL from build_predictor_split)
    candidate_objective: str = "c1"  # c1: the label's point; ranked_set: its candidate set
    rollout_mode: str = "greedy"
    ior_dwell: int = 3
    ior_radius: float = 0.1
    initial_read: str = "uniform"
    window_sampling: str = "random"
    decode_threads: int = 3
    prior: tuple[float, float] = (0.5, 0.5)  # the first frame's fixation
    nominal_dt: float = 0.6  # the planned tick: one native pair, two steps of the manifest's clock
    episode_frames: int = 16  # each visit reads a window of this many native pairs
    pair_teacher_forcing: float = 0.5  # the chance a labelled point is executed
    pair_teacher_forcing_final: float | None = None
    pair_teacher_forcing_decay_steps: int = 0
    # predictor
    predictor_dim: int = 256
    predictor_heads: int = 8
    ffn_mult: int = 2
    tap_blocks: tuple[int, ...] = (24, 18)
    routing: int = 7  # label spreads are in units of 1 / routing of the frame
    memory_slots: int = 4
    memory_blocks: int = 1
    action_blocks: int = 1
    time_scale: float = 4.0
    visit_half_life: float = 4.0
    # optimization
    lr: float = 1e-4
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    head_grad_clip: float = 1.0
    # supervision
    label_sigma: float = 0.25  # routing-target spread, in units of 1 / routing of the frame
    sft_routing_target: str = "gaussian"  # or cell: the label's own patch box (predictor_loss.py)
    coordinate_weight: float = 1.0
    hflip: float = 0.0  # the chance a visit reads its clip and labels mirrored left-right
    # checkpoints and monitoring
    save_every: int = 250
    keep_checkpoints: int = 3
    retain_steps: tuple[int, ...] = ()
    wandb_project: str | None = None
    wandb_group: str | None = None
    dev_manifest: str | None = None
    dev_labels: str | None = None
    dev_candidates: str | None = None
    eval_every: int = 0
    eval_at_start: bool = False

    def __post_init__(self) -> None:
        self.sources, self.prior = tuple(self.sources), tuple(self.prior)
        self.retain_steps, self.tap_blocks = tuple(self.retain_steps), tuple(self.tap_blocks)
        for name, allowed in (
            ("candidate_objective", ("c1", "ranked_set")),
            ("rollout_mode", DECODE_MODES),
            ("initial_read", INITIAL_READS),
            ("window_sampling", ("random", "cycle")),
            ("sft_routing_target", ROUTING_TARGETS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.hflip and self.prior[0] != 0.5:
            raise ValueError("hflip mirrors the first fixation: the prior must be centred in x")
        if (self.pair_teacher_forcing_final is None) != (not self.pair_teacher_forcing_decay_steps):
            raise ValueError("scheduled teacher forcing needs a final probability and decay steps")
        if bool(self.candidates) != (self.candidate_objective == "ranked_set"):
            raise ValueError("ranked_set needs a candidates file, and only ranked_set uses one")
        if self.candidate_objective == "ranked_set" and (
            self.sft_routing_target != "cell" or self.rollout_mode != "greedy"
        ):
            raise ValueError("ranked_set requires cell routing and greedy decoding")
        if (self.eval_every or self.eval_at_start) and not all(
            (self.dev_manifest, self.dev_labels, self.dev_candidates)
        ):
            raise ValueError("predictor evaluation requires a frozen DEV set")
        if self.initial_read == "centre_warp" and (
            self.prior != (0.5, 0.5) or self.sensor.alpha <= 0
        ):
            raise ValueError("centre_warp requires a centred prior and positive alpha")

    def teacher_forcing_at(self, step: int) -> float:
        """Probability at the start of a zero-based optimizer update; resume is stateless."""
        if self.pair_teacher_forcing_final is None:
            return self.pair_teacher_forcing
        fraction = min(max(step, 0) / self.pair_teacher_forcing_decay_steps, 1.0)
        return self.pair_teacher_forcing + fraction * (
            self.pair_teacher_forcing_final - self.pair_teacher_forcing
        )

    def predictor_config(self, vision_hidden_dim: int) -> GazePredictorConfig:
        """The predictor architecture this run trains."""
        return GazePredictorConfig(
            feature_dim=vision_hidden_dim * len(self.tap_blocks),
            dim=self.predictor_dim,
            heads=self.predictor_heads,
            ffn_mult=self.ffn_mult,
            memory_slots=self.memory_slots,
            memory_blocks=self.memory_blocks,
            action_blocks=self.action_blocks,
            routing=self.routing,
            time_scale=self.time_scale,
            visit_half_life=self.visit_half_life,
        )


class PredictorOptimizer:
    """AdamW with two groups, the action heads (`head`) and everything else (`shared`), each
    with its own learning rate and gradient-norm clip."""

    def __init__(
        self,
        predictor: GazePredictor,
        *,
        lr: float,
        head_lr: float,
        clip: float,
        head_clip: float,
        weight_decay: float,
    ) -> None:
        groups = {"shared": [], "head": []}
        for name, parameter in predictor.named_parameters():
            if parameter.requires_grad:
                group = "head" if name.split(".")[0] in HEAD_MODULES else "shared"
                groups[group].append(parameter)
        self.groups = groups
        self.clips = {"shared": clip, "head": head_clip}
        self.parameters = [p for group in groups.values() for p in group]
        self.adam = torch.optim.AdamW(
            [
                {"name": "shared", "params": groups["shared"], "lr": lr},
                {"name": "head", "params": groups["head"], "lr": head_lr},
            ],
            weight_decay=weight_decay,
        )

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self) -> dict:
        """Clip each group's gradient norm, step once; returns pre-clip norms."""
        norms = {
            name: float(
                torch.nn.utils.clip_grad_norm_(group, self.clips[name], error_if_nonfinite=True)
            )
            for name, group in self.groups.items()
        }
        self.adam.step()
        return norms

    def state_dict(self) -> dict:
        return self.adam.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.adam.load_state_dict(state)


def build_predictor(config: PredictorConfig, device: torch.device) -> AcquisitionLoop:
    """A fresh predictor reading through the frozen tower, with the vision adapter
    `vision_lora` when given."""
    model, _ = load_qwen3(config.weights, device)
    base_identity = weights_identity(config.weights)
    if config.vision_lora:
        meta = load_vision_lora(model, config.vision_lora, merge=True)
        if meta.get("base_identity") != base_identity:
            raise ValueError("vision adapter belongs to another base model")
        trained_contract = meta.get("contract", {})
        if not adapter_reads(
            dict(
                trained_contract,
                sensor=dict(trained_contract.get("sensor") or {}, pixels=config.sensor.pixels),
            ),
            config.sensor,
        ):
            raise ValueError("vision adapter does not support the predictor sensor")
        if trained_contract.get("observation_unit") != "native_pair":
            raise ValueError("vision adapter and predictor observation units differ")
    tower = FoveatedTower(model.model.visual).to(device)
    tower.eval()
    encoder = FoveatedEncoder(
        model,
        tower,
        config.sensor,
        weights_id=base_identity,
        tap_blocks=config.tap_blocks,
    )
    seed_everything(config.seed)  # after the model loads, before the predictor initializes
    predictor = GazePredictor(config.predictor_config(model.model.visual.config.hidden_size)).to(
        device
    )
    return AcquisitionLoop(
        predictor,
        encoder,
        prior=config.prior,
        nominal_dt=config.nominal_dt,
        decode_mode=config.rollout_mode,
        ior_dwell=config.ior_dwell,
        ior_radius=config.ior_radius,
        initial_read=config.initial_read,
    )


def read_checkpoint(path: Path | str) -> dict:
    """Read a released or locally trained Predictor checkpoint on CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("kind") != CHECKPOINT_KIND:
        raise ValueError("invalid predictor checkpoint header")
    contract = payload.get("contract")
    if (
        not isinstance(contract, dict)
        or not isinstance(contract.get("predictor"), dict)
        or not isinstance(contract.get("encoder"), dict)
    ):
        raise ValueError("invalid predictor checkpoint header")
    if "training_decoder" in contract:
        decoder = contract["training_decoder"]
        if not isinstance(decoder, dict) or decoder.get("mode") != "ranked_ior":
            raise ValueError("invalid predictor checkpoint decoder")
    return payload


_ABSENT = object()


def _differences(saved: Any, current: Any, path: str = "") -> list[str]:
    """Where two contracts differ, as dotted field paths (encoder.vision_lora_id)."""
    if isinstance(saved, dict) and isinstance(current, dict):
        return [
            found
            for key in sorted(saved.keys() | current.keys())
            for found in _differences(
                saved.get(key, _ABSENT), current.get(key, _ABSENT), f"{path}.{key}" if path else key
            )
        ]
    absent = saved is _ABSENT or current is _ABSENT
    if absent or json.dumps(saved, sort_keys=True) != json.dumps(current, sort_keys=True):
        return [path]
    return []


def _load_checked_state(loop: AcquisitionLoop, payload: dict, path: Path | str) -> dict:
    saved, current = payload["contract"], loop.contract()
    if json.dumps(saved, sort_keys=True, allow_nan=False) != json.dumps(
        current, sort_keys=True, allow_nan=False
    ):
        fields = ", ".join(_differences(saved, current))
        raise ValueError(f"{path} was trained under another contract (differs in: {fields})")
    # PyTorch may cast dtypes or copy earlier parameters before reporting a later mismatch.
    state = payload.get("state_dict")
    expected = loop.predictor.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError(f"{path}: invalid predictor state keys")
    for name, target in expected.items():
        source = state[name]
        if (
            not isinstance(source, torch.Tensor)
            or source.shape != target.shape
            or source.dtype != target.dtype
            or source.layout != target.layout
            or source.is_meta
        ):
            raise ValueError(f"{path}: incompatible predictor tensor {name}")
    loop.predictor.load_state_dict(state, strict=True)
    return payload


def load_checkpoint(loop: AcquisitionLoop, path: Path | str) -> dict:
    """Load predictor weights trained under exactly this loop's contract."""
    payload = read_checkpoint(path)
    return _load_checked_state(loop, payload, path)


def loop_from_checkpoint(
    path: Path | str,
    model: Qwen3VLForConditionalGeneration,
    tower: FoveatedTower,
    *,
    device: torch.device | str,
    allow_repeated_single: bool = False,
) -> tuple[AcquisitionLoop, dict]:
    """(loop, payload): the AcquisitionLoop a checkpoint's contract describes, reading through
    `model` (with its merged adapter, if any) and `tower`, loaded and verified once. The base's
    identity is the one the checkpoint records: the base weights are never hashed here."""
    payload = read_checkpoint(path)
    contract = payload["contract"]
    encoder = contract["encoder"]
    if not allow_repeated_single and (
        encoder.get("observation_unit") != NATIVE_PAIR
        or encoder.get("pair_input", "native") != "native"
    ):
        raise ValueError("video inference requires native frame pairs")
    decoder = contract.get("training_decoder", {})
    loop = AcquisitionLoop(
        GazePredictor(GazePredictorConfig(**contract["predictor"])).to(device),
        FoveatedEncoder(
            model,
            tower,
            SensorConfig(**encoder["sensor"]),
            weights_id=encoder["weights"],
            tap_blocks=tuple(encoder["tap_blocks"]),
            observation_unit=encoder.get("observation_unit", NATIVE_PAIR),
            pair_input=encoder.get("pair_input", "native"),
        ),
        prior=tuple(contract["prior"]),
        nominal_dt=contract["nominal_dt"],
        decode_mode=decoder.get("mode", "greedy"),
        ior_dwell=decoder.get("dwell", 3),
        ior_radius=decoder.get("radius", 0.1),
        initial_read=contract.get("initial_read", "uniform"),
    )
    return loop, _load_checked_state(loop, payload, path)


def mirrored(clip: Clip, labels: dict[int, GazeLabel]) -> tuple[Clip, dict[int, GazeLabel]]:
    """The clip read mirrored left-right: every frame flipped, every label's x to 1 - x."""
    frames = [frame.flip(-1) for frame in clip.frames]
    flipped = {
        n: GazeLabel(None if g.x is None else 1.0 - g.x, g.y, g.fovea) for n, g in labels.items()
    }
    return Clip(frames, clip.stamps, clip.numbers, clip.records), flipped


def window_start(starts: list[int], *, seed: int, video: tuple, visit: int) -> int:
    """Exhaust a deterministic permutation of legal starts before repeating a window."""
    if not starts:
        raise ValueError(f"{video}: no window has a labelled decision")
    cycle, offset = divmod(visit, len(starts))
    generator = torch.Generator().manual_seed(seeded(seed, WINDOW_CYCLE_VERSION, video, cycle))
    return starts[int(torch.randperm(len(starts), generator=generator)[offset])]


def load_window(
    entry: dict,
    labels: dict[int, GazeLabel],
    config: PredictorConfig,
    chance: float,
    *,
    episode_visit: int = 0,
) -> Clip:
    """Decode one legal pair window using the configured random or complete-cycle sampler."""
    labelled = {n for n, label in labels.items() if label.has_gaze}
    starts = pair_window_starts(entry, labelled, config.episode_frames)
    if config.window_sampling == "cycle":
        first = window_start(
            starts, seed=config.seed, video=tuple(entry["video"]), visit=episode_visit
        )
    else:
        first = starts[int(chance * len(starts))]
    frames = 2 * config.episode_frames
    if config.media_root is None:
        clip = load_acquisition_window(entry, first, frames, threads=config.decode_threads)
    else:
        clip = load_acquisition_window(
            entry, first, frames, threads=config.decode_threads, media_root=config.media_root
        )
    return pair_clip_drop_tail(clip)


def fit_episode(
    loop: AcquisitionLoop,
    clip: Clip,
    labels: dict[int, GazeLabel],
    config: PredictorConfig,
    *,
    scale: float,
    generator: torch.Generator,
    candidates: dict | None = None,
    step: int = 0,
) -> dict:
    """Fit the labelled points of one visit and accumulate their gradients."""
    loss, metrics = pair_episode(
        loop,
        clip,
        labels,
        teacher_forcing=config.teacher_forcing_at(step),
        generator=generator,
        sigma=config.label_sigma,
        coordinate_weight=config.coordinate_weight,
        routing=config.sft_routing_target,
        candidates=candidates,
        rollout_mode=config.rollout_mode,
    )
    (loss * scale).backward()
    return metrics


def wandb_row(row: dict) -> dict:
    """A log row as W&B scalars: time, gradient norms, peak memory and the mean of every numeric
    episode metric (this rank's episodes)."""
    scalars = {"seconds": row["seconds"], "gpu_peak_gb": row["gpu_peak_bytes"] / 2**30}
    scalars.update({f"grad_norm/{k}": v for k, v in row["grad_norms"].items()})
    values: dict[str, list[float]] = {}
    for episode in row["episodes"]:
        for key, value in episode.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.setdefault(key, []).append(float(value))
    scalars.update({f"train/{k}": sum(v) / len(v) for k, v in values.items()})
    return scalars


@dataclass
class PredictorRun:
    """A predictor run's parts and its position, which is the same on every rank."""

    config: PredictorConfig
    out: Path
    rank: int
    world: int
    device: torch.device
    loop: AcquisitionLoop
    optimizer: PredictorOptimizer
    sampler: DomainBalancedSampler
    rows: dict[tuple, dict]
    labels: dict
    candidates: dict | None
    dev: PredictorDev | None
    wandb: Any = None
    step: int = 0
    last_eval_step: int = -1


def open_predictor_run(
    config: PredictorConfig, out: Path, rank: int, world: int, device: torch.device, *, resume: bool
) -> PredictorRun:
    """The labelled clips, DEV set and AcquisitionLoop of the run in `out`, resumed from its
    last.pt or with its configuration recorded; every RNG then holds the training state, not
    monitoring draws."""
    run_config = dict(config=json.loads(json.dumps(asdict(config))), world=world)
    record_run_config(out, run_config, resume=resume, rank=rank)
    manifest = load_acquisition_manifest(config.manifest)
    timing = clock_contract(manifest, expected="observation")
    if not math.isclose(config.nominal_dt, 2 * timing["nominal_dt"]):
        raise ValueError("nominal_dt must be twice the manifest's clock: a pair spans two frames")
    labels = load_labels(config.labels)
    entries = [
        e
        for e in manifest["fit"]
        if (not config.sources or e["source"] in config.sources) and tuple(e["video"]) in labels
    ]
    candidates = None
    if config.candidates:
        candidates = load_candidates(config.candidates, entries)
    dev = load_predictor_dev(config)
    rows = {tuple(e["video"]): e for e in entries}
    sampler = DomainBalancedSampler(entries, config.seed, config.batch_videos)

    loop = build_predictor(config, device)
    loop.encoder.reader_outputs = False  # the predictor reads the taps only
    optimizer = PredictorOptimizer(
        loop.predictor,
        lr=config.lr,
        head_lr=config.head_lr,
        clip=config.grad_clip,
        head_clip=config.head_grad_clip,
        weight_decay=config.weight_decay,
    )
    run = PredictorRun(
        config=config,
        out=out,
        rank=rank,
        world=world,
        device=device,
        loop=loop,
        optimizer=optimizer,
        sampler=sampler,
        rows=rows,
        labels=labels,
        candidates=candidates,
        dev=dev,
    )
    if resume:
        saved = load_checkpoint(loop, out / "last.pt")
        if len(saved["rng"]) != world:
            raise ValueError("resume checkpoint world size differs from this run")
        optimizer.load_state_dict(saved["optimizer"])
        run.step = saved["step"]
        if dev is not None:
            run.last_eval_step = saved.get("last_eval_step", -1)
        training_rng = saved["rng"][rank]
    else:
        training_rng = capture_rng(device)
    if rank == 0:
        run.wandb = wandb_run(
            config.wandb_project, config.wandb_group, out, dict(asdict(config), world=world)
        )
    # Monitoring startup is not a training draw. It can import libraries or
    # allocate random IDs; neither a fresh run nor a resume inherits those draws.
    restore_rng(training_rng, device)
    return run


def save_checkpoint(run: PredictorRun) -> None:
    """Save last.pt and a step checkpoint with every rank's RNG; keep the newest
    keep_checkpoints step files besides retain_steps."""
    rng = gather([capture_rng(run.device)], run.world)
    if run.rank:
        return
    config, out, step = run.config, run.out, run.step
    payload = dict(
        kind=CHECKPOINT_KIND,
        contract=run.loop.contract(),
        state_dict={k: v.cpu() for k, v in run.loop.predictor.state_dict().items()},
        optimizer=run.optimizer.state_dict(),
        step=step,
        rng=rng,
    )
    if run.dev is not None:
        payload["last_eval_step"] = run.last_eval_step
    atomic_save(payload, out / "last.pt")
    atomic_save(payload, out / f"step{step:07d}.pt")
    rotating = [
        p for p in sorted(out.glob("step*.pt")) if int(p.stem[4:]) not in config.retain_steps
    ]
    for old in rotating[: max(0, len(rotating) - config.keep_checkpoints)]:
        old.unlink()
    status = dict(step=step, complete=step == config.steps)
    if run.dev is not None:
        status["last_eval_step"] = run.last_eval_step
    atomic_json(status, out / "status.json")


def evaluation_due(config: PredictorConfig, step: int) -> bool:
    """Whether the frozen DEV set is scored after update `step`."""
    return step == config.steps or bool(config.eval_every and step % config.eval_every == 0)


def evaluate_dev(run: PredictorRun) -> None:
    """Score the frozen DEV set once per step, on every rank (evaluate_predictor_dev restores the
    training RNG)."""
    if run.dev is None or run.last_eval_step == run.step:
        return
    report = evaluate_predictor_dev(
        run.loop, run.config, run.dev, step=run.step, rank=run.rank, world=run.world
    )
    if run.rank == 0:
        atomic_json(report, run.out / "eval" / f"step{run.step:07d}.json")
        print(json.dumps(dict(predictor_dev_step=run.step, macro=report["macro"])), flush=True)
        run.wandb = wandb_log(
            run.wandb, {f"dev/{name}": value for name, value in report["macro"].items()}, run.step
        )
    run.last_eval_step = run.step


def chance(seed: int, name: str) -> float:
    """A uniform draw keyed by (seed, name)."""
    return float(torch.rand((), generator=torch.Generator().manual_seed(seeded(seed, name))))


def train_visit(run: PredictorRun, position: int, accumulation: int) -> dict:
    """One sample position of an update: its pair window, mirrored by chance, fitted with the
    gradients accumulated; the episode row."""
    config = run.config
    draw = run.sampler.draw(position)
    video = draw.video
    seed = seeded(config.seed, position, video)
    clip = load_window(
        run.rows[video],
        run.labels[video],
        config,
        chance(seed, "window"),
        episode_visit=draw.episode_visit,
    )
    visit = (clip, run.labels[video])
    flip = bool(config.hflip) and chance(seed, "hflip") < config.hflip
    if flip:
        visit = mirrored(*visit)
    visit_candidates = None if run.candidates is None else run.candidates[video]
    if flip and visit_candidates is not None:
        visit_candidates = mirror_candidates(visit_candidates)
    metrics = fit_episode(
        run.loop,
        *visit,
        config,
        scale=1 / accumulation,
        generator=torch.Generator().manual_seed(seeded(seed, "pair_teacher_forcing")),
        candidates=visit_candidates,
        step=run.step,
    )
    if config.hflip:
        metrics["hflip"] = flip
    return dict(
        video=list(video),
        position=position,
        episode_visit=draw.episode_visit,
        window=list(clip.numbers),
        **metrics,
    )


def train_update(run: PredictorRun) -> dict:
    """One optimizer update over this rank's share of batch_videos sample positions; its log row."""
    config, device = run.config, run.device
    started = time.monotonic()
    run.optimizer.zero_grad()
    accumulation = config.batch_videos // run.world
    episodes = [
        train_visit(
            run, run.step * config.batch_videos + local * run.world + run.rank, accumulation
        )
        for local in range(accumulation)
    ]
    average_gradients(run.optimizer.parameters)
    grad_norms = run.optimizer.step()
    run.step += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(
        step=run.step,
        seconds=max_over_ranks(time.monotonic() - started, device),
        grad_norms=grad_norms,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),
        episodes=episodes,
    )


def log_update(run: PredictorRun, row: dict, log: TextIO) -> None:
    """Write an update's row to this rank's log; from rank 0, a summary line and W&B scalars."""
    log.write(json.dumps(row) + "\n")
    log.flush()
    if run.rank == 0:
        print(json.dumps({k: v for k, v in row.items() if k != "episodes"}), flush=True)
        if run.wandb is not None:
            run.wandb = wandb_log(run.wandb, wandb_row(row), run.step)


def train_predictor(
    config: PredictorConfig, out: Path | str, *, resume: bool = False, stop_after: int = 0
) -> None:
    """Train into `out`; see the module docstring. SIGUSR1 or SIGTERM saves and stops after the
    current update, so a run is trained in time-limited segments by resuming it."""
    out = Path(out)
    with distributed_run(out, resume=resume) as (rank, world, device):
        if config.batch_videos % world:
            raise ValueError("batch_videos must be divisible by the world size")
        run = open_predictor_run(config, out, rank, world, device, resume=resume)
        stop = StopRequest()
        if (run.step == 0 and config.eval_at_start) or (
            run.step > 0 and evaluation_due(config, run.step)
        ):
            evaluate_dev(run)
        end = min(config.steps, stop_after or config.steps)
        with (out / f"train_rank{rank}_from{run.step}_{time.time_ns()}.jsonl").open("x") as log:
            while run.step < end and not any_rank(stop.requested, device):
                log_update(run, train_update(run), log)
                if evaluation_due(config, run.step):
                    evaluate_dev(run)
                if run.step % config.save_every == 0 or run.step in config.retain_steps:
                    save_checkpoint(run)
        save_checkpoint(run)
        if run.wandb is not None:
            run.wandb.finish()
