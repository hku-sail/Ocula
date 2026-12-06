"""Train the Reader's vision LoRA with frozen language-model answer loss.

Questions from one video share the visual forward. Their gradients accumulate
on detached visual tokens, then pass through the tower in one backward.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import torch
import torch.nn.functional as F

from ocula.data.acquisition import (
    Clip,
    clock_contract,
    load_acquisition_entry,
    load_acquisition_manifest,
)
from ocula.data.labels import load_labels
from ocula.data.mcq import mcq_query
from ocula.data.pairs import pair_clip_repeat_tail
from ocula.data.qa_schedule import CompleteQASchedule
from ocula.models.geometry import AnyLayout, SensorConfig, check_warp, sensor_layout
from ocula.models.lora import (
    add_vision_lora,
    load_vision_lora,
    load_vision_lora_state,
    save_vision_lora,
    vision_lora_named_parameters,
)
from ocula.models.qwen3 import (
    READER_VERSION,
    EmbeddedReader,
    FoveatedEncoder,
    Observation,
    load_qwen3,
    weights_identity,
)
from ocula.models.tower import FoveatedTower
from ocula.rollout import INITIAL_READS
from ocula.training.qa import evaluation_questions
from ocula.utils import (
    StopRequest,
    any_rank,
    atomic_json,
    atomic_save,
    atomic_write,
    average_gradients,
    capture_rng,
    distributed_run,
    file_hash,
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

WARP_FRAME = (1080, 1920)  # where the fovea is checked for folds before training (check_warp)


@dataclass
class ReaderConfig:
    """Everything a Reader run depends on."""

    manifest: str
    weights: str
    media_root: str | None = None
    decode_threads: int = 1
    initial_read: str = "uniform"
    qa_alphas: tuple[float, float] = (0.43, 0.60)  # training strengths: the adapter's alpha_range
    trajectory_random_probability: float = 0.0
    sources: tuple[str, ...] = ()  # the training sources, which every run names
    seed: int = 47
    steps: int = 0  # 0 or the schedule's length: two complete QA passes
    batch_videos: int = 8
    questions: int = 8  # QA per shared-video group
    # the sensor of development reads, which may set their own strength
    sensor: SensorConfig = field(default_factory=lambda: SensorConfig(alpha=0.43))
    centre_probability: float = 0.5
    # whole training clips use native uniform reads, not alpha-zero warps
    train_uniform: bool = False
    vision_lora_rank: int = 32  # the LoRA on the vision blocks and mergers (lora.py)
    vision_lora_alpha: int = 64
    lr_vision: float = 1e-4  # the vision LoRA
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    save_every: int = 250
    keep_steps: tuple[int, ...] = ()  # saves kept beyond the last three
    gradient_checkpointing: bool = True
    trajectory_labels: str | None = None  # exact executed reads on the acquisition clock
    trajectory_sources: tuple[str, ...] = ()  # these sources read the ledger's placements
    trajectory_chunk: int = 16
    trajectory_nominal_dt: float = 0.6
    eval_every: int = 0  # fixed development reads; 0 disables checkpoint selection
    eval_at_start: bool = False  # record/allow the initial adapter as the step-zero baseline
    eval_split: str = "dev"  # the training manifest's development split, every clip and MCQ
    eval_seed: int = 0  # deliberately independent of the training seed
    eval_reads: tuple[dict, ...] = ()  # empty: centre fovea at the configured sensor
    wandb_project: str | None = None  # log to W&B from rank 0 (credentials from the environment)
    wandb_group: str | None = None

    def __post_init__(self) -> None:
        if self.initial_read not in INITIAL_READS:
            raise ValueError(
                f"initial_read must be one of {INITIAL_READS}, got {self.initial_read!r}"
            )
        if bool(self.trajectory_labels) != bool(self.trajectory_sources):
            raise ValueError("execution trajectories need trajectory_labels and trajectory_sources")
        if self.trajectory_random_probability and not self.trajectory_labels:
            raise ValueError("random trajectory augmentation requires a trajectory ledger")
        split = self.eval_split.lower()
        development = split in ("dev", "val", "validation") or split.endswith(
            ("_dev", "_val", "_validation")
        )
        if (self.eval_every or self.eval_at_start) and ("test" in split or not development):
            raise ValueError("checkpoint selection requires a development/validation split")
        names = [read.get("name") for read in self.eval_reads]
        if len(set(names)) != len(names) or any(
            read.get("trajectory", False) != bool(read.get("label_set")) for read in self.eval_reads
        ):
            raise ValueError("eval reads need distinct names; labelled reads are trajectory reads")

    def contract(self) -> dict:
        """The reads the adapter is trained on; a run that loads it reads the same ones."""
        contract = dict(
            sensor=asdict(self.sensor),
            alpha_range=sorted(self.qa_alphas),
            centre_probability=self.centre_probability,
            train_uniform=self.train_uniform,
            reader=READER_VERSION,
            observation_unit="native_pair",
            initial_read=self.initial_read,
            qa_alphas=list(self.qa_alphas),
            trajectory_random_probability=self.trajectory_random_probability,
        )
        if self.trajectory_labels:
            contract["execution_trajectories"] = dict(
                sha256=file_hash(self.trajectory_labels),
                sources=list(self.trajectory_sources),
                chunk=self.trajectory_chunk,
                nominal_dt=self.trajectory_nominal_dt,
                observation_unit="native_pair",
                missing="error",
            )
        contract["vision_lora"] = dict(rank=self.vision_lora_rank, alpha=self.vision_lora_alpha)
        return contract


def load_training_clip(
    entry: dict, threads: int = 1, *, media_root: Path | str | None = None
) -> Clip:
    """A clip's native pairs."""
    if media_root is None:
        return pair_clip_repeat_tail(load_acquisition_entry(entry, threads=threads))
    return pair_clip_repeat_tail(
        load_acquisition_entry(entry, threads=threads, media_root=media_root)
    )


def training_layouts(
    clip: Clip,
    config: ReaderConfig,
    *,
    video: Sequence[str],
    visit: int,
    gaze: dict | None = None,
    uniform: bool = False,
    strict_gaze: bool = False,
    scheduled_alpha: float | None = None,
) -> tuple[list[AnyLayout], list[torch.Tensor], list[dict]]:
    """Layouts and fixations of a clip visit; they never depend on the questions. Training reads at
    the schedule's `scheduled_alpha`, evaluation at the sensor's strength. With `gaze` (frame
    number -> GazeLabel), a labelled later frame is read at its label instead of the centre or a
    random point; `uniform` reads every frame whole. The draws are the same either way. Only
    training draws the random trajectory augmentation."""
    generator = torch.Generator().manual_seed(
        seeded(config.seed, tuple(video), visit, "reader-layouts-v3")
    )
    torch.rand(2, generator=generator)  # the stream's first two draws are unused
    alpha = config.sensor.alpha if scheduled_alpha is None else scheduled_alpha
    sensor = replace(config.sensor, alpha=alpha)
    layouts, fixations, rows = [], [], []
    augment_random = False
    if strict_gaze and scheduled_alpha is not None and config.trajectory_random_probability:
        augment_rng = torch.Generator().manual_seed(
            seeded(config.seed, tuple(video), visit, "trajectory-random-v1")
        )
        augment_random = (
            float(torch.rand((), generator=augment_rng)) < config.trajectory_random_probability
        )
    for index, frame in enumerate(clip.frames):
        centre = float(torch.rand((), generator=generator)) < config.centre_probability
        point = torch.rand(2, generator=generator, dtype=torch.float64)
        reset = index % config.trajectory_chunk == 0
        centre_reset = config.initial_read == "centre_warp" and reset
        fovea = not uniform and (index > 0 or config.initial_read == "centre_warp")
        label = (gaze or {}).get(int(clip.numbers[index]))
        if strict_gaze:
            if label is None or label.fovea is None:
                raise ValueError(
                    f"missing explicit executed read for {tuple(video)} frame {clip.numbers[index]}"
                )
            if reset and label.fovea != (config.initial_read == "centre_warp"):
                raise ValueError("trajectory reset differs from initial_read")
            if label.fovea and not label.has_gaze:
                raise ValueError("an executed foveated read needs a gaze point")
            fovea = not uniform and label.fovea
        if centre_reset:
            fixation = torch.tensor([0.5, 0.5])
        elif fovea and augment_random:
            fixation = point.float()
        elif fovea and label is not None and label.has_gaze:
            fixation = torch.tensor([label.x, label.y], dtype=torch.float32)
        else:
            fixation = torch.tensor([0.5, 0.5]) if centre or not fovea else point.float()
        layout = sensor_layout(
            (int(frame.shape[-2]), int(frame.shape[-1])), fixation.tolist(), fovea, sensor
        )
        layouts.append(layout)
        fixations.append(fixation)
        rows.append(
            dict(
                frame=clip.numbers[index],
                fovea=fovea,
                alpha=alpha if fovea else 0.0,
                fixation=fixation.tolist(),
                tokens=layout.tokens,
                **(
                    {"trajectory_random_augmented": augment_random}
                    if strict_gaze and config.trajectory_random_probability
                    else {}
                ),
            )
        )
    return layouts, fixations, rows


def load_placements(config: ReaderConfig) -> dict:
    """The executed reads of the placement ledger (video -> frame -> GazeLabel), or {}."""
    return load_labels(config.trajectory_labels) if config.trajectory_labels else {}


def detached(observations: list[Observation]) -> list[Observation]:
    """Copies whose visual tokens are fresh leaves that collect the reader's gradients."""
    return [
        replace(
            o,
            embeds=o.embeds.detach().requires_grad_(),
            deepstack=tuple(d.detach().requires_grad_() for d in o.deepstack),
        )
        for o in observations
    ]


def backward_through_tower(observations: list[Observation], leaves: list[Observation]) -> None:
    """Send the leaves' accumulated gradients through the tower in one backward."""
    outputs, grads = [], []
    for observation, leaf in zip(observations, leaves, strict=True):
        for output, copy in zip(
            (observation.embeds, *observation.deepstack),
            (leaf.embeds, *leaf.deepstack),
            strict=True,
        ):
            if not output.requires_grad:
                continue
            outputs.append(output)
            grads.append(torch.zeros_like(output) if copy.grad is None else copy.grad)
    if outputs:
        torch.autograd.backward(outputs, grads)


@dataclass
class ReaderDev:
    entries: list[dict]
    reads: tuple[dict, ...]
    labels: dict[str, dict]


def load_reader_dev(config: ReaderConfig, manifest: dict) -> ReaderDev:
    """Fix the development clips and reads of `manifest`'s `eval_split` before loading model
    weights."""
    if config.eval_split not in manifest["splits"]:
        raise ValueError(f"development split {config.eval_split!r} is missing")
    entries = sorted(
        manifest["splits"][config.eval_split],
        key=lambda e: (
            e["source"],
            seeded(config.eval_seed, tuple(e["video"]), "pe-dev-clips-v1"),
            tuple(e["video"]),
        ),
    )
    if not entries:
        raise ValueError("development selection is empty")
    sources = {entry["source"] for entry in entries}
    reads = config.eval_reads or ({"name": "fovea", "centre_probability": 1.0},)
    labels = {
        read["name"]: load_labels(read["label_set"]) for read in reads if read.get("label_set")
    }
    for read in reads:
        if read.get("sources") and set(read["sources"]) - sources:
            raise ValueError(f"development read {read['name']} names an absent source")
        applicable = [
            e for e in entries if not read.get("sources") or e["source"] in read["sources"]
        ]
        if read["name"] in labels:
            applicable = [e for e in applicable if tuple(e["video"]) in labels[read["name"]]]
        if not applicable:
            raise ValueError(f"development read {read['name']} has no labelled/applicable clips")
        if not read.get("uniform", False):
            sensor = replace(
                config.sensor, **{k: read[k] for k in ("alpha", "pixels", "radius") if k in read}
            )
            check_warp(sensor, [WARP_FRAME])
    return ReaderDev(entries, tuple(reads), labels)


def dev_metrics(scores: dict[str, list[dict]]) -> dict:
    """Micro metrics within a cell, macro selection across read/source cells."""

    def aggregate(rows: list[dict]) -> dict:
        return dict(
            questions=len(rows),
            accuracy=sum(r["correct"] for r in rows) / len(rows),
            ce=sum(r["ce"] for r in rows) / len(rows),
        )

    reads, cells = {}, []
    for name, rows in scores.items():
        if not rows:
            raise ValueError(f"development read {name} produced no MCQ scores")
        sources = {
            source: aggregate([r for r in rows if r["source"] == source])
            for source in sorted({r["source"] for r in rows})
        }
        reads[name] = dict(aggregate(rows), sources=sources)
        cells.extend(sources.values())
    return dict(
        macro_accuracy=sum(c["accuracy"] for c in cells) / len(cells),
        macro_ce=sum(c["ce"] for c in cells) / len(cells),
        reads=reads,
    )


@torch.no_grad()
def evaluate_reader_dev(
    config: ReaderConfig,
    plan: ReaderDev,
    encoder: FoveatedEncoder,
    reader: EmbeddedReader,
    *,
    rank: int,
    world: int,
    step: int,
) -> dict:
    """The same held-out reads at every checkpoint; gather sharded scores on every rank.

    Clips outside a read's labels skip it. Evaluation restores model modes and training RNG.
    """
    model, tower = reader.model, encoder.tower
    modes = model.training, tower.training
    model.eval()
    tower.eval()
    scores: dict[str, list[dict]] = {read["name"]: [] for read in plan.reads}
    devices = [encoder.device] if encoder.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            for entry in plan.entries[rank::world]:
                applicable_reads = [
                    read
                    for read in plan.reads
                    if (not read.get("sources") or entry["source"] in read["sources"])
                    and (
                        read["name"] not in plan.labels
                        or tuple(entry["video"]) in plan.labels[read["name"]]
                    )
                ]
                if not applicable_reads:
                    continue
                clip = load_training_clip(
                    entry, config.decode_threads, media_root=config.media_root
                )
                questions = evaluation_questions(
                    clip.records, seed=config.eval_seed, video=tuple(entry["video"])
                )
                if not questions:
                    continue
                inputs = [
                    mcq_query(clip.records[index], rotation, reader.tokenizer)
                    for index, rotation in questions
                ]
                queries = [(prompt, ids) for prompt, ids, _ in inputs]
                for read in applicable_reads:
                    labels = plan.labels.get(read["name"])
                    sensor = replace(
                        config.sensor,
                        **{k: read[k] for k in ("alpha", "pixels", "radius") if k in read},
                    )
                    settings = replace(
                        config,
                        seed=config.eval_seed,
                        sensor=sensor,
                        centre_probability=read.get("centre_probability", 1.0),
                    )
                    if read.get("trajectory", False):
                        layouts, fixations, _ = training_layouts(
                            clip,
                            settings,
                            video=entry["video"],
                            visit=0,
                            gaze=labels[tuple(entry["video"])],
                            strict_gaze=True,
                        )
                    else:
                        layouts, fixations, _ = training_layouts(
                            clip,
                            settings,
                            video=entry["video"],
                            visit=0,
                            uniform=read.get("uniform", False),
                        )
                    observed = encoder.encode_frames(clip.frames, layouts, fixations, taps=False)
                    outputs = reader.answer(observed, clip.stamps, queries)
                    for (index, rotation), (_, _, target), logits in zip(
                        questions, inputs, outputs, strict=True
                    ):
                        logp = F.log_softmax(logits.float(), -1)
                        row = dict(
                            video=entry["video"],
                            parent=entry["parent"],
                            source=entry["source"],
                            uid=clip.records[index]["question_uid"],
                            rotation=rotation,
                            correct=int(logits.argmax()) == target,
                            ce=-float(logp[target]),
                            option_logp=logp.tolist(),
                            visual_tokens=sum(o.tokens for o in observed),
                        )
                        scores[read["name"]].append(row)
    finally:
        model.train(modes[0])
        tower.train(modes[1])
    scores = {name: gather(rows, world) for name, rows in scores.items()}
    for rows in scores.values():
        rows.sort(key=lambda r: (tuple(r["video"]), r["uid"], r["rotation"]))
    metrics = dev_metrics(scores)
    return dict(
        step=step,
        metrics=metrics,
        scores=scores,
        selection=dict(metric="macro_accuracy", value=metrics["macro_accuracy"], direction="max"),
    )


def step_summary(
    episodes: list[dict], sources: Sequence[str], device: torch.device, world: int
) -> dict[str, float]:
    """Per training source, over every rank: the mean question loss and accuracy of one update."""
    totals = torch.zeros(len(sources), 3, dtype=torch.float64, device=device)
    for episode in episodes:
        if episode.get("padding"):
            continue
        row = sources.index(episode["source"])
        for question in episode["questions"]:
            totals[row] += torch.tensor(
                [question["loss"], float(question["correct"]), 1.0], device=device
            )
    if world > 1:
        torch.distributed.all_reduce(totals)
    out = {}
    for source, (loss, correct, count) in zip(sources, totals.tolist(), strict=True):
        if count:
            out[f"train/loss_{source}"] = loss / count
            out[f"train/acc_{source}"] = correct / count
    total = totals.sum(0).tolist()
    if total[2]:
        out["train/loss"] = total[0] / total[2]
        out["train/acc"] = total[1] / total[2]
    return out


def flat_metrics(value: object, prefix: str) -> dict[str, float]:
    """Numeric leaves of a nested metrics dict as `prefix/a/b` keys."""
    out: dict[str, float] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(flat_metrics(item, f"{prefix}/{key}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        out[prefix] = float(value)
    return out


def save_best_vision_lora(
    model: Qwen3VLForConditionalGeneration, out: Path, step: int, meta: dict
) -> dict:
    """A separately retained best adapter; regular-step pruning cannot remove it."""
    path = out / f"best_vision_lora_step{step:07d}.pt"
    save_vision_lora(model, path, meta)
    atomic_write(out / "best_vision_lora.pt", path.read_bytes())
    return dict(vision_lora_file=path.name)


def prune_step_checkpoints(out: Path, keep_steps: Sequence[int]) -> None:
    """Retain the last three regular saves and explicit steps, independently of best companions."""
    for previous in sorted(out.glob("vision_lora_step*.pt"))[:-3]:
        if int(previous.stem.rsplit("step", 1)[1]) not in keep_steps:
            previous.unlink()


@dataclass
class ReaderRun:
    """A Reader run's parts and its position, which is the same on every rank."""

    config: ReaderConfig
    out: Path
    rank: int
    world: int
    device: torch.device
    encoder: FoveatedEncoder
    reader: EmbeddedReader
    params: list[torch.nn.Parameter]
    optimizer: torch.optim.Optimizer
    sampler: CompleteQASchedule
    rows: dict[tuple, dict]
    trajectories: dict
    development: ReaderDev | None
    contract: dict
    training_manifest: str
    wandb: Any = None
    step: int = 0
    best: dict | None = None
    last_eval_step: int = -1
    last_saved: tuple[int, int] | None = None


def build_reader(
    config: ReaderConfig, device: torch.device
) -> tuple[FoveatedEncoder, EmbeddedReader, list[tuple[str, torch.nn.Parameter]]]:
    """The base model with a fresh vision LoRA, in training mode: the encoder, the reader and the
    LoRA's named parameters."""
    model, processor = load_qwen3(config.weights, device)
    base_id = weights_identity(config.weights)
    tower = FoveatedTower(model.model.visual).to(device)
    torch.manual_seed(config.seed + 1)  # the adapters' A matrices: the same on every rank
    add_vision_lora(model, config.vision_lora_rank, config.vision_lora_alpha)
    vision = vision_lora_named_parameters(model)
    model.train()
    tower.train()
    tower.checkpointing = config.gradient_checkpointing
    if config.gradient_checkpointing:
        model.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    encoder = FoveatedEncoder(model, tower, config.sensor, weights_id=base_id)
    return encoder, EmbeddedReader(model, processor), vision


def open_reader_run(
    config: ReaderConfig, out: Path, rank: int, world: int, device: torch.device, *, resume: bool
) -> ReaderRun:
    """The schedule, development reads and model of the run in `out`, resumed from its last.pt or
    with its configuration recorded. Every RNG is seeded before the model loads."""
    run_config = dict(config=json.loads(json.dumps(asdict(config))), world=world)
    record_run_config(out, run_config, resume=resume, rank=rank)
    manifest = load_acquisition_manifest(config.manifest)
    clock_contract(manifest, expected="observation")
    entries = [e for e in manifest["fit"] if e["source"] in config.sources]
    sampler = CompleteQASchedule(
        entries,
        config.seed,
        config.batch_videos,
        questions=config.questions,
        alphas=config.qa_alphas,
        steps=config.steps,
    )
    development = None
    if config.eval_every or config.eval_at_start:
        development = load_reader_dev(config, manifest)
    seed_everything(config.seed)
    encoder, reader, vision = build_reader(config, device)
    run = ReaderRun(
        config=config,
        out=out,
        rank=rank,
        world=world,
        device=device,
        encoder=encoder,
        reader=reader,
        params=[p for _, p in vision],
        optimizer=torch.optim.AdamW(
            [
                dict(
                    params=[p for _, p in vision],
                    name="vision",
                    base_lr=config.lr_vision,
                    lr=config.lr_vision,
                    weight_decay=config.weight_decay,
                )
            ]
        ),
        sampler=sampler,
        rows={tuple(e["video"]): e for e in entries},
        trajectories=load_placements(config),
        development=development,
        contract=config.contract(),
        training_manifest=manifest["manifest_sha256"],
    )
    if resume:
        resume_reader(run)
    if rank == 0:
        run.wandb = wandb_run(
            config.wandb_project,
            config.wandb_group,
            out,
            dict(config=asdict(config), contract=run.contract, steps=sampler.steps),
        )
    return run


def resume_reader(run: ReaderRun) -> None:
    """Continue from last.pt: the adapter, the optimizer, the position and this rank's RNG."""
    state = torch.load(run.out / "last.pt", map_location="cpu", weights_only=True)
    load_vision_lora_state(run.reader.model, run.out / state["vision_lora_file"])
    run.optimizer.load_state_dict(state["optimizer"])
    run.step = state["step"]
    run.best = state.get("best")
    run.last_eval_step = state.get("last_eval_step", -1)
    run.last_saved = (run.step, run.last_eval_step)
    if run.best is not None and run.rank == 0:
        best_vision_path = run.out / run.best["vision_lora_file"]
        atomic_write(run.out / "best_vision_lora.pt", best_vision_path.read_bytes())
    restore_rng(state["rng"][run.rank], run.device)


def adapter_meta(run: ReaderRun, **extra: Any) -> dict:
    """The metadata saved with the adapter at the run's current step."""
    config = run.config
    return dict(
        rank=config.vision_lora_rank,
        alpha=config.vision_lora_alpha,
        base_identity=run.encoder.weights_id,
        contract=run.contract,
        step=run.step,
        training_manifest=run.training_manifest,
        **extra,
    )


def save_checkpoint(run: ReaderRun) -> None:
    """Save the adapter and last.pt with every rank's RNG; a step and evaluation already saved
    (including a resume that has not trained) are skipped before the RNG collective, rather than
    rewriting files last.pt already references."""
    key = (run.step, run.last_eval_step)
    if key == run.last_saved:
        return
    rng = gather([capture_rng(run.device)], run.world)
    if run.rank == 0:
        out, step = run.out, run.step
        vision_path = out / f"vision_lora_step{step:07d}.pt"
        save_vision_lora(run.reader.model, vision_path, adapter_meta(run))
        atomic_save(
            dict(
                step=step,
                optimizer=run.optimizer.state_dict(),
                rng=rng,
                best=run.best,
                last_eval_step=run.last_eval_step,
                vision_lora_file=vision_path.name,
            ),
            out / "last.pt",
        )
        prune_step_checkpoints(out, run.config.keep_steps)
        status = dict(step=step, steps=run.sampler.steps, complete=step == run.sampler.steps)
        if run.development is not None:
            status["last_eval_step"] = run.last_eval_step
        atomic_json(status, out / "status.json")
    run.last_saved = key


def evaluate_and_select(run: ReaderRun) -> None:
    """Score the development reads at this step; keep the adapter if it is the best so far."""
    step = run.step
    result = evaluate_reader_dev(
        run.config,
        run.development,
        run.encoder,
        run.reader,
        rank=run.rank,
        world=run.world,
        step=step,
    )
    run.last_eval_step = step
    selection = result["selection"]
    improved = run.best is None or selection["value"] > run.best["selection"]["value"]
    if improved:
        run.best = dict(step=step, selection=selection, metrics=result["metrics"])
    run.wandb = wandb_log(
        run.wandb, flat_metrics(dict(metrics=result["metrics"], selection=selection), "dev"), step
    )
    if run.rank == 0:
        atomic_json(result, run.out / f"dev_step{step:07d}.json")
        if improved:
            meta = adapter_meta(run, development_selection=selection)
            run.best.update(save_best_vision_lora(run.reader.model, run.out, step, meta))
            atomic_json(run.best, run.out / "best.json")
        print(
            json.dumps(dict(step=step, development=selection, best_step=run.best["step"])),
            flush=True,
        )


def set_learning_rate(
    optimizer: torch.optim.Optimizer, config: ReaderConfig, step: int, steps: int
) -> None:
    """Linear warmup over warmup_steps, then cosine decay to min_lr_ratio of each base rate."""
    warm = min(1.0, (step + 1) / max(1, config.warmup_steps))
    decay = config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (
        1
        + math.cos(
            math.pi * max(0, step - config.warmup_steps) / max(1, steps - config.warmup_steps)
        )
    )
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * warm * decay


def train_visit(run: ReaderRun, position: int, scale: float) -> dict:
    """One sample position of an update: the clip's reads, every planned question's loss
    backward on detached visual tokens, then one backward through the tower; the episode row."""
    config, sampler = run.config, run.sampler
    draw = sampler.draw(position)
    if draw is None:
        return dict(position=position, padding=True, questions=[])
    entry = run.rows[draw.video]
    source_weight = sampler.question_weights[entry["source"]]
    clip = load_training_clip(entry, config.decode_threads, media_root=config.media_root)
    strict_gaze = entry["source"] in config.trajectory_sources
    layouts, fixations, frames = training_layouts(
        clip,
        config,
        video=draw.video,
        visit=draw.episode_visit,
        gaze=run.trajectories[tuple(draw.video)] if strict_gaze else None,
        uniform=config.train_uniform,
        strict_gaze=strict_gaze,
        scheduled_alpha=sampler.alpha(position),
    )
    observations = run.encoder.encode_frames(clip.frames, layouts, fixations, taps=False)
    leaves = detached(observations)
    plan = sampler.question_plan(position, clip.records)
    inputs = [
        mcq_query(clip.records[index], rotation, run.reader.tokenizer) for index, rotation in plan
    ]
    questions = []
    for (index, rotation), (prompt, answer, target) in zip(plan, inputs, strict=True):
        logits, cost = run.reader.option_logits(
            leaves, clip.stamps, prompt, answer, return_stats=True
        )
        target_index = torch.tensor([target], device=logits.device)
        loss = F.cross_entropy(logits.float()[None], target_index) * source_weight
        (loss * scale).backward()
        questions.append(
            dict(
                uid=clip.records[index]["question_uid"],
                rotation=rotation,
                loss=float(loss.detach()),
                correct=int(logits.detach().argmax()) == target,
                input_cost=cost,
            )
        )
    backward_through_tower(observations, leaves)
    del observations, leaves
    return dict(
        position=position,
        video=list(draw.video),
        parent=entry["parent"],
        source=entry["source"],
        read_policy=(
            "uniform"
            if config.train_uniform
            else "placement_proposal"
            if strict_gaze
            else "centre_or_random"
        ),
        source_loss_weight=source_weight,
        episode_visit=draw.episode_visit,
        questions=questions,
        frames=frames,
        visual_tokens=sum(r["tokens"] for r in frames),
    )


def train_update(run: ReaderRun) -> dict:
    """One optimizer update over this rank's share of batch_videos sample positions; its log row."""
    config, device = run.config, run.device
    started = time.monotonic()
    run.optimizer.zero_grad(set_to_none=True)
    set_learning_rate(run.optimizer, config, run.step, run.sampler.steps)
    accumulation = config.batch_videos // run.world
    scale = run.sampler.backward_scale(accumulation)
    episodes = [
        train_visit(run, run.step * config.batch_videos + local * run.world + run.rank, scale)
        for local in range(accumulation)
    ]
    average_gradients(run.params)
    norm = torch.nn.utils.clip_grad_norm_(run.params, config.grad_clip, error_if_nonfinite=True)
    grad_norms = dict(vision=float(norm))
    run.optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    run.step += 1
    return dict(
        step=run.step,
        seconds=max_over_ranks(time.monotonic() - started, device),
        lr={g["name"]: g["lr"] for g in run.optimizer.param_groups},
        grad_norms=grad_norms,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(device),
        episodes=episodes,
    )


def log_update(run: ReaderRun, row: dict, log: TextIO) -> None:
    """Write an update's row to this rank's log; per-source losses to W&B; a summary line."""
    log.write(json.dumps(row) + "\n")
    log.flush()
    summary = step_summary(row["episodes"], run.config.sources, run.device, run.world)
    if run.wandb is not None:
        metrics = dict(summary, seconds=row["seconds"])
        metrics.update({f"lr/{name}": value for name, value in row["lr"].items()})
        metrics.update({f"grad_norm/{name}": value for name, value in row["grad_norms"].items()})
        run.wandb = wandb_log(run.wandb, metrics, run.step)
    if run.rank == 0:
        print(json.dumps({k: v for k, v in row.items() if k != "episodes"}), flush=True)


def train_reader(
    config: ReaderConfig, out: Path | str, *, resume: bool = False, stop_after: int = 0
) -> None:
    """Train the vision LoRA, resumably. A fovea at the strongest QA strength that folds at a gaze
    of an 11 x 11 grid on WARP_FRAME is refused before anything loads. SIGUSR1 or SIGTERM saves
    and stops after the current update."""
    if not config.sources:
        raise ValueError("a Reader run names its training sources")
    if config.initial_read != "centre_warp":
        raise ValueError("Reader training requires centre-warp resets")
    check_warp(replace(config.sensor, alpha=max(config.qa_alphas)), [WARP_FRAME])
    out = Path(out)
    with distributed_run(out, resume=resume) as (rank, world, device):
        if config.batch_videos % world:
            raise ValueError("batch_videos must be divisible by world size")
        run = open_reader_run(config, out, rank, world, device, resume=resume)
        stop = StopRequest()
        start = run.step == 0 and run.last_eval_step < 0
        if run.development is not None and config.eval_at_start and start:
            evaluate_and_select(run)
            save_checkpoint(run)
        steps = run.sampler.steps
        end = min(steps, stop_after or steps)
        with (out / f"train_rank{rank}_from{run.step}_{time.time_ns()}.jsonl").open("x") as log:
            while run.step < end and not any_rank(stop.requested, device):
                log_update(run, train_update(run), log)
                if run.development is not None and (
                    (config.eval_every and run.step % config.eval_every == 0) or run.step == steps
                ):
                    evaluate_and_select(run)
                if run.step % config.save_every == 0 or run.step in config.keep_steps:
                    save_checkpoint(run)
        save_checkpoint(run)
        if run.wandb is not None:
            run.wandb.finish()


def evaluation_checkpoint(base_id: str, vision_lora_path: Path | str | None) -> dict:
    """A saved vision LoRA's metadata, refused before any weights load when it adapts another
    base. Without one, the base model is evaluated."""
    if vision_lora_path is None:
        return dict(step=0, contract=None, training_manifest=None, vision_lora=None)
    meta = torch.load(vision_lora_path, map_location="cpu", weights_only=True)["meta"]
    if meta["base_identity"] != base_id:
        raise ValueError("vision_lora checkpoint base identity mismatch")
    return dict(
        step=meta["step"],
        contract=meta["contract"],
        training_manifest=meta.get("training_manifest"),
        vision_lora=dict(path=str(Path(vision_lora_path).resolve()), meta=meta),
    )


def evaluate_reader(
    config: ReaderConfig, out: Path | str, *, vision_lora_path: Path | str | None = None
) -> dict:
    """Evaluate a saved vision LoRA, or the frozen base, on the fixed development reads. The
    output directory must be new; nothing trains."""
    out = Path(out)
    with distributed_run(out) as (rank, world, device):
        manifest = load_acquisition_manifest(config.manifest)
        clock_contract(manifest, expected="observation")
        plan = load_reader_dev(config, manifest)
        base_id = weights_identity(config.weights)
        checkpoint = evaluation_checkpoint(base_id, vision_lora_path)
        if (
            checkpoint["contract"] is not None
            and checkpoint["contract"].get("observation_unit") != "native_pair"
        ):
            raise ValueError("evaluation observation unit differs from adapter training contract")
        model, processor = load_qwen3(config.weights, device)
        tower = FoveatedTower(model.model.visual).to(device)
        if vision_lora_path is not None:
            load_vision_lora(model, vision_lora_path, merge=False)
        encoder = FoveatedEncoder(model, tower, config.sensor, weights_id=base_id)
        reader = EmbeddedReader(model, processor)
        result = evaluate_reader_dev(
            config, plan, encoder, reader, rank=rank, world=world, step=checkpoint["step"] or 0
        )
        result["identity"] = dict(
            config=asdict(config),
            base_identity=base_id,
            checkpoint=checkpoint,
            world=world,
        )
        if rank == 0:
            atomic_json(result, out / "summary.json")
            atomic_json(
                dict(
                    complete=True,
                    mode="evaluation",
                    vision_lora=None if vision_lora_path is None else str(vision_lora_path),
                ),
                out / "status.json",
            )
            print(
                json.dumps(dict(mode="evaluation", selection=result["selection"], out=str(out))),
                flush=True,
            )
    return result
