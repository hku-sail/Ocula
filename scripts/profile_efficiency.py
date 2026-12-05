r"""Profile streaming inference on the efficiency sample: synchronized latency per stage, FLOPs and
peak memory of every read of one panel of configs/eval/efficiency.yaml, batch 1, one question at a
time.

Observations arrive one at a time. Each is read through the sensor, the ViT and the mergers
(`acquire`), then reduced by per-observation token selection (`select`) or followed by the
Predictor's step on it, which chooses the next fixation (`control`). The question starts clip-level
token selection (`clip_select`) and the Reader's prefill and option scoring (`answer`). Every
interval of a pass belongs to one stage. A gaze read runs the evaluator's own loop
(evaluate.loop_scores) through timing views of its encoder and Reader, so it computes what
its accuracy run computed. Uniform and compressed reads and controls (a seeded random gaze) encode
one observation per tower pass, a control's warp planned at its evaluator position as the frame
arrives. Decoding the frames precedes every pass.

Each question is profiled once under FlopCounterMode (FLOPs per stage), then --rounds times with
the reads' order rotated per question and round; the first timed round records peak memory. The
first --warmup questions run once untimed. One JSON per read lands in OUT;
scripts/tools/efficiency_report.py summarizes them.

    python -m scripts.profile_efficiency --panel gaze --out OUT/gaze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from ocula.config import load_yaml
from ocula.data.eval_protocol import (
    decoded_frames,
    legal_frames,
    local_media,
    pair_clip,
    sample_frames,
    shrink_short_side,
    validate_manifest,
)
from ocula.data.source_clock import decode_grouped
from ocula.models.compress import compress, encoded_layout
from ocula.models.lora import load_vision_lora
from ocula.models.qwen3 import load_qwen3, weights_identity
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.training.qa import score_questions
from ocula.utils import atomic_json, file_hash, prepare_run_dir
from scripts import evaluate as ep

STAGES = ("acquire", "select", "control", "clip_select", "answer")
CLIP_LEVEL = ("evs",)  # token selections over the whole clip; the others select per observation
SDPA = [
    torch.ops.aten._scaled_dot_product_efficient_attention,
    torch.ops.aten._scaled_dot_product_flash_attention,
    torch.ops.aten._scaled_dot_product_cudnn_attention,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu,
]


def sdpa_flops(query, key, value, *_, **__) -> int:
    """Attention FLOPs from the query's heads, so grouped-query keys and values count too: two
    matrix products, 2 b h s_q s_k (d_q + d_v)."""
    b, h, s_q, d_q = query
    return 2 * b * h * s_q * key[-2] * (d_q + value[-1])


def flop_counter() -> FlopCounterMode:
    """PyTorch's FLOP counter with attention counted by sdpa_flops (its own formula refuses the
    Reader's grouped-query attention)."""
    return FlopCounterMode(display=False, custom_mapping=dict.fromkeys(SDPA, sdpa_flops))


class Clock:
    """The stage boundaries of one streaming pass: `mark(stage)` charges the interval since the
    previous boundary to `stage`, in synchronized seconds or, while `counter` counts, in FLOPs."""

    def __init__(self, device: torch.device, counter: FlopCounterMode | None = None) -> None:
        self.device, self.counter = device, counter
        self.start()

    def now(self) -> float:
        if self.counter is not None:
            return float(self.counter.get_total_flops())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def start(self) -> None:
        self.totals = dict.fromkeys(STAGES, 0.0)
        self.last = self.now()

    def mark(self, stage: str) -> None:
        now = self.now()
        self.totals[stage] += now - self.last
        self.last = now


class TimedEncoder:
    """An encoder whose reads are stage boundaries: the interval before a read was the Predictor's
    (`control`), the read itself is `acquire`."""

    def __init__(self, encoder, clock: Clock) -> None:
        self.encoder, self.clock = encoder, clock

    def encode(self, frame, fixation, fovea):
        self.clock.mark("control")
        observation = self.encoder.encode(frame, fixation, fovea)
        self.clock.mark("acquire")
        return observation

    def encode_frames(self, frames, layouts, fixations, *, taps=True):
        self.clock.mark("control")
        observations = self.encoder.encode_frames(frames, layouts, fixations, taps=taps)
        self.clock.mark("acquire")
        return observations


class TimedReader(ep.ReportingReader):
    """The panel's Reader with its answer as a stage boundary: the interval before it is charged
    to `before` (on a gaze read, its last Predictor step and the question's tokenization), the
    answer itself to `answer`."""

    clock: Clock
    before = "answer"

    def answer(self, observations, stamps, queries):
        self.clock.mark(self.before)
        outputs = super().answer(observations, stamps, queries)
        self.clock.mark("answer")
        return outputs


def timed_predictor(loop: AcquisitionLoop, clock: Clock) -> AcquisitionLoop:
    """`loop`'s settings over its own predictor and its encoder seen through `clock`."""
    return AcquisitionLoop(
        loop.predictor,
        TimedEncoder(loop.encoder, clock),
        nominal_dt=loop.nominal_dt,
        prior=loop.prior,
        decode_mode=loop.decode_mode,
        ior_dwell=loop.ior_dwell,
        ior_radius=loop.ior_radius,
        initial_read=loop.initial_read,
    )


def stream(reader: TimedReader, read: str, entry: tuple, video: dict, clip, clock: Clock) -> dict:
    """One streaming pass of `read` over `clip` with its stages on `clock`: the question's row,
    with the tokens encoded before any selection."""
    encoder, settings, placements, _ = entry
    key, records = (video["bench"], video["video_id"]), video["records"]
    reader.clock = clock
    if isinstance(placements, ep.Loop) and placements.policy is not None:
        loop = replace(placements, policy=timed_predictor(placements.policy, clock))
        reader.before = "control"
        clock.start()
        row = ep.loop_scores(
            reader, TimedEncoder(encoder, clock), loop, clip, records, settings.sensor, key
        )[0]
        clock.mark("answer")
        return dict(row, encoded_tokens=row["visual_tokens"], observations=len(clip.frames))
    compression = ep.read_compression(read)
    method = None if compression is None else compression.method
    if isinstance(placements, ep.Loop):  # a control: each warp is planned when its frame arrives
        loop = placements
        layouts = fixations = None
    else:
        layouts, fixations = placements(clip, dict(video=list(key)))  # fixed for the read
        if compression is not None:
            layouts = [
                encoded_layout(tuple(f.shape[-2:]), encoder.sensor.pixels, compression.factor)
                for f in clip.frames
            ]
    reader.before = "answer"
    clock.start()
    observations, encoded = [], 0
    for index, (pair, number) in enumerate(zip(clip.frames, clip.numbers, strict=True)):
        if layouts is None:
            start = index - index % loop.chunk
            layout = ep.control_layout(loop, clip, start, index, settings.sensor, key)
            fixation = torch.tensor(layout.gaze, dtype=torch.float32)
        else:
            layout, fixation = layouts[index], fixations[index]
        observation = encoder.encode_frames([pair], [layout], [fixation], taps=False)
        clock.mark("acquire")
        encoded += observation[0].tokens
        if method is not None and method not in CLIP_LEVEL:
            observation, _ = compress(observation, compression, key=key, numbers=[number])
            clock.mark("select")
        observations += observation
    if method in CLIP_LEVEL:
        observations, _ = compress(observations, compression, key=key, numbers=clip.numbers)
        clock.mark("clip_select")
    rows = score_questions(
        reader, observations, clip.stamps, records, [(i, 0) for i in range(len(records))]
    )
    ep.attach_option_outputs(rows, records, reader)
    clock.mark("answer")
    tokens = sum(o.tokens for o in observations)
    return dict(
        rows[0], visual_tokens=tokens, encoded_tokens=encoded, observations=len(clip.frames)
    )


def read_clip(video: dict, frames_spec: str, side: int | None):
    """The read's native pairs of `video`, sampled and decoded as score_video does."""
    with local_media(video["media"]) as media:
        pts, legal, cut = legal_frames(media, video)
        indices = sample_frames(pts, legal, frames_spec)
        try:
            images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in indices])
        except RuntimeError as error:
            if "missing frame_index" not in str(error):
                raise
            indices = sample_frames(pts, decoded_frames(media, pts, legal, cut), frames_spec)
            images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in indices])
    frames = [shrink_short_side(np.asarray(images[i].convert("RGB")), side) for i in indices]
    tensors = [torch.from_numpy(f.transpose(2, 0, 1).copy()) for f in frames]
    return pair_clip(tensors, pts, indices, video["records"])


def load_sample(path: Path, digest: str, per_set: int | None) -> list[dict]:
    """The sample's videos, each with only its sampled question, in sample order; `per_set` keeps
    each set's first questions (smoke runs)."""
    if file_hash(path) != digest:
        raise SystemExit(f"{path}: not the sample the protocol names")
    sample = json.loads(path.read_text())
    videos = {}
    for bench, manifest_sha256 in sample["manifest_sha256"].items():
        raw = (Path(sample["manifests_dir"]) / f"{bench}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise SystemExit(f"{bench}: the manifest changed since the sample was drawn")
        for line in raw.decode().splitlines():
            if line.strip():
                video = json.loads(line)
                videos[bench, video["video_id"]] = video
    out, kept = [], {}
    for query in sample["queries"]:
        kept[query["set"]] = kept.get(query["set"], 0) + 1
        if per_set is not None and kept[query["set"]] > per_set:
            continue
        video = dict(videos[query["set"], query["video_id"]])
        video["records"] = [video["records"][query["record"]]]
        if video["records"][0]["question_uid"] != query["uid"]:
            raise SystemExit(f"{query['uid']}: the sample does not match its manifest")
        out.append(video)
    validate_manifest(out)
    return out


def gpu_state() -> str:
    """The allocated GPU, its clocks, temperature, power and memory (nvidia-smi)."""
    query = "name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.draw,memory.used"
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def environment(model) -> dict:
    """The host, the software and the numeric settings of a panel."""
    import transformers

    return dict(
        host=platform.node(),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        dtype=str(model.dtype),
        attention=model.config._attn_implementation,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        batch=1,
    )


def load_panel(config: dict, panel: dict, device: torch.device):
    """The panel's Reader (its adapter merged), reads and their encoders, as the evaluator builds
    them, and the weights it read."""
    model, processor = load_qwen3(config["weights"], device)
    base = weights_identity(config["weights"])
    if panel.get("vision_lora"):
        load_vision_lora(model, panel["vision_lora"], expected_base_identity=base)
    tower = FoveatedTower(model.model.visual).to(device).eval()
    reads = {read: ep.parse_read(read) for read in panel["reads"]}
    encoders = ep.build_dup_reads(
        reads,
        model,
        tower,
        base,
        {},
        panel.get("predictors", {}),
        initial_read=config["initial_read"],
        episode_frames=config["episode_frames"],
    )
    weights = dict(path=config["weights"], vision_lora=panel.get("vision_lora"))
    return model, TimedReader(model, processor), reads, encoders, weights


def profile_question(run, names: list[str], index: int, rounds: int, device) -> dict[str, dict]:
    """One question: a counted pass of every read, then `rounds` timed passes of every read in an
    order rotated by question and round; the first timed round records peak memory."""
    units = {}
    for read in names:
        with flop_counter() as counter:
            clock = Clock(device, counter)
            row = run(read, clock)
        units[read] = dict(
            uid=row["uid"],
            observations=row["observations"],
            encoded_tokens=int(row["encoded_tokens"]),
            reader_tokens=int(row["visual_tokens"]),
            flops=clock.totals,
            flops_prediction=row["prediction"],
            rounds=[],
        )
    for r in range(rounds):
        shift = (index + r) % len(names)
        for read in names[shift:] + names[:shift]:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            resident = torch.cuda.memory_allocated(device)
            clock = Clock(device)
            row = run(read, clock)
            unit = units[read]
            unit["rounds"].append(dict(clock.totals, prediction=row["prediction"]))
            if row["visual_tokens"] != unit["reader_tokens"]:
                raise RuntimeError(f"{read}: {row['uid']} read another number of tokens")
            if r == 0:
                peak = torch.cuda.max_memory_allocated(device)
                unit["memory"] = dict(resident_bytes=resident, peak_bytes=peak)
    for unit in units.values():
        predictions = [p["prediction"] for p in unit["rounds"]]
        unit.update(prediction=predictions[0], stable=len(set(predictions)) == 1)
    return units


def profile(config: dict, name: str, args) -> None:
    """Profile every read of panel `name` on the sample and write one JSON per read."""
    panel = config["panels"][name]
    config = config | panel
    videos = load_sample(Path(config["sample"]), config["sample_sha256"], args.per_set)
    out = prepare_run_dir(args.out, resume=False)
    device = torch.device("cuda")
    started = dict(gpu=gpu_state(), time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    model, reader, reads, encoders, weights = load_panel(config, panel, device)
    names = list(reads)
    records: dict[str, list] = {read: [] for read in names}
    runtime_name = ep.resolve_runtime(panel["runtime"], device, encoders)
    with (
        ep.inference_execution(runtime_name, encoders) as execution,
        ep.memoize_geometry(execution.raster_plan) as forget,
    ):
        warmup = min(args.warmup, len(videos))
        for index, video in enumerate([*videos[:warmup], *videos]):
            clips = {}
            for frames_spec, _, _, side in reads.values():
                if (frames_spec, side) not in clips:
                    clips[frames_spec, side] = read_clip(video, frames_spec, side)

            def run(read, clock, video=video, clips=clips):
                forget()  # as the evaluator forgets the warps of every video
                frames_spec, _, _, side = reads[read]
                entry = execution.encoders[read]
                return stream(reader, read, entry, video, clips[frames_spec, side], clock)

            if index < warmup:  # kernels, the allocator, CUDA graphs and numba; untimed
                for read in names:
                    run(read, Clock(device))
                continue
            question = index - warmup
            units = profile_question(run, names, question, args.rounds, device)
            state = gpu_state()  # after every question: the clocks and temperature it ran at
            for read, unit in units.items():
                records[read].append(
                    dict(unit, set=video["bench"], video=video["video_id"], gpu=state)
                )
            print(question, video["bench"], video["video_id"], state, flush=True)
    finished = dict(gpu=gpu_state(), time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    runtime_record = dict(requested=panel["runtime"], **execution.metadata)
    for read in names:
        _, settings, placements, kind = encoders[read]
        predictor = None
        if isinstance(placements, ep.Loop):
            predictor = dict(name=kind, spec=panel["predictors"][kind])
        atomic_json(
            dict(
                panel=name,
                read=read,
                reads=names,
                runtime=runtime_record,
                weights=weights,
                predictor=predictor,
                sensor=dict(pixels=settings.sensor.pixels, alpha=settings.sensor.alpha),
                sample=dict(
                    path=config["sample"], sha256=config["sample_sha256"], questions=len(videos)
                ),
                rounds=args.rounds,
                warmup=warmup,
                code=dict(profiler=file_hash(__file__), evaluator=file_hash(ep.__file__)),
                environment=dict(environment(model), started=started, finished=finished),
                records=records[read],
            ),
            out / f"{ep.read_name(read)}.json",
        )
    print("profiled", name, "->", out, flush=True)


def apply_overrides(config: dict, panel_name: str, args: argparse.Namespace) -> dict:
    """Return a copy of `config` with CLI path overrides applied to `panel_name`."""
    panels = config["panels"]
    panel = dict(panels[panel_name])
    if args.weights is not None:
        panel["weights"] = args.weights
    if args.sample is not None:
        panel["sample"] = str(args.sample)
    if args.vision_lora is not None:
        panel["vision_lora"] = str(args.vision_lora)
    if args.predictor:
        predictors = dict(panel.get("predictors") or {})
        read_names = {ep.parse_read(read)[2].partition(":")[0] for read in panel["reads"]}
        seen: set[str] = set()
        for item in args.predictor:
            name, sep, spec = item.partition("=")
            if not sep or not name or not spec:
                raise ValueError(f"--predictor must be NAME=SPEC, got {item!r}")
            if name not in read_names or name == "uniform":
                raise ValueError(f"panel {panel_name!r} has no predictor read {name!r}")
            if name in seen:
                raise ValueError(f"duplicate --predictor override: {name!r}")
            seen.add(name)
            predictors[name] = spec
        panel["predictors"] = predictors
    return config | {"panels": panels | {panel_name: panel}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panel", required=True, help="a panel of the cost protocol")
    parser.add_argument(
        "--out", type=Path, required=True, help="the profile directory: one JSON per read"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/efficiency.yaml"),
        help="the cost protocol YAML",
    )
    parser.add_argument("--weights", help="override the base Qwen3-VL weights path")
    parser.add_argument(
        "--sample", type=Path, help="local copy of the sample JSON pinned by sample_sha256"
    )
    parser.add_argument("--vision-lora", type=Path, help="override the panel's vision LoRA path")
    parser.add_argument(
        "--predictor",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help="override a panel predictor entry (repeatable)",
    )
    parser.add_argument("--rounds", type=int, help="timed rounds per question (the protocol's)")
    parser.add_argument("--warmup", type=int, help="untimed warm-up questions (the protocol's)")
    parser.add_argument("--per-set", type=int, help="each set's first N questions (smoke)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml(args.config)
    if args.panel not in config["panels"]:
        raise SystemExit(f"--panel must be one of {sorted(config['panels'])}")
    try:
        config = apply_overrides(config, args.panel, args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args.rounds = config["rounds"] if args.rounds is None else args.rounds
    args.warmup = config["warmup"] if args.warmup is None else args.warmup
    if args.rounds < 1 or args.warmup < 0:
        raise SystemExit("--rounds must be positive and --warmup nonnegative")
    profile(config, args.panel, args)


if __name__ == "__main__":
    main()
