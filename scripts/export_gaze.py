r"""Run a trained Predictor (AcquisitionLoop) on a benchmark manifest and write its causal
fixations as a --label-set file: the native-pair closed loop of evaluate.loop_scores on the
frames one read sees (eval_protocol.sample_frames), in episodes of --chunk observations, each
starting with the Predictor's reset read and decoded as the checkpoint was trained. Resizing is
disabled unless an explicit --shared-input-short-side matches the evaluator's :sSIDE. The predictor
never sees a question.

    python -m scripts.export_gaze --weights WEIGHTS --checkpoint CKPT.pt \
        --manifest M.jsonl --frames 0.3s@256 --out labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ocula.data.acquisition import contract_hash
from ocula.data.eval_protocol import (
    decoded_frames,
    legal_frames,
    local_media,
    pair_clip,
    parse_frames,
    sample_frames,
    sampling_receipt,
    shrink_short_side,
    validate_unit,
    video_parent,
)
from ocula.data.labels import write_labels
from ocula.data.source_clock import decode_grouped
from ocula.models.qwen3 import load_qwen3, weights_identity
from ocula.models.tower import FoveatedTower
from ocula.rollout import RESET_VERSION
from ocula.training.predictor import loop_from_checkpoint
from ocula.utils import file_hash, gather, init_distributed


def export_video(loop, video, args) -> dict:
    validate_unit(video)
    with local_media(video["media"], media_root=args.media_root) as media:
        pts, legal, cut = legal_frames(media, video)

        def run(indices):
            result = shared_loop_rollouts(loop, media, pts, indices, args)
            if cut is not None:
                result["frame_cut"] = cut
            return result

        try:
            return run(legal)
        except RuntimeError as error:
            if "missing frame_index" not in str(error):
                raise
            return run(decoded_frames(media, pts, legal, cut))


def shared_loop_rollouts(loop, media, pts, legal, args) -> dict:
    """Export the native-pair deterministic closed loop used by loop_scores.

    Every sampled source frame has an explicit read, including the Predictor's initial read at
    each episode boundary. A singleton episode is a reset read without a decision. An odd source
    tail keeps pair_clip's repeated-frame observation and any preceding action in that episode.
    """
    clock = parse_frames(args.frames)[1]
    if clock is None or not math.isclose(2 * clock, loop.nominal_dt):
        raise ValueError("exact shared-loop replay needs the predictor's observation clock")
    indices = sample_frames(pts, legal, args.frames)
    images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in indices])
    side = args.shared_input_short_side
    tensors = {
        i: torch.from_numpy(
            shrink_short_side(np.asarray(images[i].convert("RGB")), side).transpose(2, 0, 1).copy()
        )
        for i in indices
    }
    clip = pair_clip([tensors[i] for i in indices], pts, indices, [])
    observation_ids = clip.numbers
    initial_read = loop.initial_read
    reset_label = dict(g=0.0, x=0.5, y=0.5) if initial_read == "centre_warp" else dict(g=1.0)
    labels, calls, observed, runs = {}, 0, 0, 0
    for start in range(0, len(observation_ids), args.chunk):
        group = observation_ids[start : start + args.chunk]
        labels[str(group[0])] = dict(reset_label)
        if len(group) == 1:
            continue
        path = loop.rollout(
            clip.frames[start : start + args.chunk],
            clip.stamps[start : start + args.chunk],
            mode=loop.decode_mode,
        )
        calls += path.encoder_calls
        observed += len(group)
        runs += 1
        for frame, action in zip(group[1:], path.actions, strict=True):
            point = action.fixation
            labels[str(frame)] = dict(g=0.0, x=float(point[0]), y=float(point[1]))
    return dict(
        frames=labels,
        reader_frames=len(observation_ids),
        rollouts=runs,
        predictor_observations=observed,
        encoder_calls=calls,
        predictor_clock="exact_shared_loop_native_pair_v1",
        observation_unit="native_pair",
        source_frames=len(indices),
        odd_tail_repeated=bool(len(indices) % 2),
        shared_input_short_side=side,
        initial_read=initial_read,
        reset_version=RESET_VERSION if initial_read == "centre_warp" else "uniform_reset_v1",
        reset_episode_frames=observation_ids[:: args.chunk],
        uniform_episode_frames=observation_ids[:: args.chunk] if initial_read == "uniform" else [],
        sampling=sampling_receipt(pts, legal, indices, args.frames),
    )


def load_predictor(checkpoint: str, weights: str, vision_lora: str | None, device):
    """The loop of `checkpoint` reading through the base `weights` with the merged
    `vision_lora`, if given; its contract must name both (loop_from_checkpoint)."""
    model, _ = load_qwen3(weights, device)
    base = weights_identity(weights)
    if vision_lora:
        from ocula.models.lora import load_vision_lora

        load_vision_lora(model, vision_lora, expected_base_identity=base)
    tower = FoveatedTower(model.model.visual).to(device)
    tower.eval()
    loop, _ = loop_from_checkpoint(checkpoint, model, tower, weights_id=base, device=device)
    return loop


def main() -> None:
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("--weights", required=True, help="the base model the predictor reads with")
    cli.add_argument("--vision-lora", help="the vision adapter the predictor was trained with")
    cli.add_argument(
        "--checkpoint", required=True, help="the trained predictor checkpoint (predictor.pt)"
    )
    cli.add_argument("--manifest", type=Path, required=True, help="the benchmark manifest (JSONL)")
    cli.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="base directory for relative media paths in the manifest "
        "(falls back to OCULA_MEDIA_ROOT or data/media)",
    )
    cli.add_argument(
        "--frames", required=True, help="the evaluation sampling clock and cap, DTs@CAP"
    )
    cli.add_argument("--out", type=Path, required=True, help="the label set to write (JSONL)")
    cli.add_argument(
        "--chunk",
        type=int,
        default=16,
        help="observations per episode (scripts.evaluate --episode-frames)",
    )
    cli.add_argument(
        "--shared-input-short-side",
        type=int,
        help="the evaluator's explicit :sSIDE; omitted means original size",
    )
    cli.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke)")
    args = cli.parse_args()
    if parse_frames(args.frames)[1] is None:
        cli.error("--frames must specify the predictor's observation clock as DTs@CAP")
    if args.limit < 0:
        cli.error("--limit must be nonnegative")
    if args.chunk < 2:
        cli.error("--chunk must be at least 2")
    if args.shared_input_short_side is not None and args.shared_input_short_side < 32:
        cli.error("--shared-input-short-side must be at least 32")
    if args.out.exists():
        raise FileExistsError(args.out)
    videos = [json.loads(line) for line in args.manifest.read_text().splitlines() if line]
    if args.limit:
        videos = videos[: args.limit]
    rank, world, device = init_distributed()
    loop = load_predictor(args.checkpoint, args.weights, args.vision_lora, device)
    loop.requires_grad_(False).eval()
    loop.encoder.reader_outputs = False
    common = dict(
        source="ocula_predictor_v1",
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_sha256=file_hash(args.checkpoint),
        policy_contract_sha256=contract_hash(loop.contract()),
        sensor=asdict(loop.encoder.sensor),
        reader_frames_spec=[args.frames],
        predictor_dt=loop.nominal_dt,
        chunk=args.chunk,
        mode=loop.decode_mode,
        decoder_contract=dict(dwell=loop.ior_dwell, radius=loop.ior_radius)
        if loop.decode_mode == "ranked_ior"
        else None,
        exact_shared_loop=True,
        initial_read=loop.initial_read,
        manifest_sha256=file_hash(args.manifest),
    )
    rows, failures = [], []
    with torch.no_grad():
        for video in videos[rank::world]:
            try:
                result = export_video(loop, video, args)
                identity = dict(
                    video=[video["bench"], video["video_id"]], parent=video_parent(video)
                )
            except Exception as error:  # reported; the read of this video then has no labels
                failures.append(
                    dict(video=video["video_id"], error=f"{type(error).__name__}: {error}")
                )
                continue
            rows.append({**identity, "complete": True, **result, **common})
    rows, failures = gather(rows, world), gather(failures, world)
    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_labels(args.out, rows)
        (args.out.parent / (args.out.stem + ".failures.json")).write_text(
            json.dumps(failures, indent=1)
        )
        print(f"{len(rows)} videos, {len(failures)} failures -> {args.out}", flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if failures:
        raise SystemExit("incomplete gaze export: see the adjacent .failures.json report")


if __name__ == "__main__":
    main()
