r"""Single-video Ocula demo: run MCQ or open-ended QA and optionally export a 3-panel MP4/GIF
and gaze trajectory JSON.

    python -m scripts.demo --video assets/demo.mp4 \
        --question "Where are the three people sitting?" \
        --out-video outputs/demo.mp4 --out-gif outputs/demo.gif --out-json outputs/demo.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from ocula.pipeline import DEFAULT_MODEL_ID, RELEASE_ALIASES, OculaPipeline
from ocula.utils import atomic_json
from ocula.visualize import export_comparison


def resolve_model_arg(model: str) -> str:
    return RELEASE_ALIASES.get(model.lower(), model)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="official release (Hub ID, or shorthand '8B'/'4B') or a local checkpoint directory "
        "with vision_lora.pt and predictor.pt",
    )
    parser.add_argument(
        "--base-model",
        help="base Qwen3-VL model (Hub ID or local directory); default: the checkpoint's own base",
    )
    parser.add_argument("--base-revision", help="Hub revision of the base model")
    parser.add_argument("--video", type=Path, required=True, help="input video file")
    parser.add_argument("--question", required=True, help="question to ask about the video")
    parser.add_argument(
        "--options",
        nargs="+",
        help="multiple-choice options (omit for open-ended free-form generation)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="maximum generated tokens in open-ended mode",
    )
    parser.add_argument("--frames", default="0.3s@256", help="frame sampling spec (DTs@CAP)")
    parser.add_argument("--episode-frames", type=int, default=16, help="observations per episode")
    parser.add_argument("--device", default="cuda", help="torch device (cuda or cpu)")
    parser.add_argument(
        "--runtime",
        choices=("auto", "fast", "reference"),
        default="auto",
        help="inference runtime: auto selects fast on CUDA and reference on CPU",
    )
    parser.add_argument("--cache-dir", type=Path, help="HuggingFace Hub cache directory")
    parser.add_argument("--out-video", type=Path, help="optional 3-panel comparison H.264 MP4")
    parser.add_argument("--out-gif", type=Path, help="optional 3-panel comparison adaptive GIF")
    parser.add_argument("--out-json", type=Path, help="optional output JSON with answer and gaze")
    parser.add_argument("--fps", type=float, help="output video/GIF playback frame rate")
    parser.add_argument("--panel-width", type=int, default=360, help="per-panel width in pixels")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model_id = resolve_model_arg(args.model)
    pipe = OculaPipeline.from_pretrained(
        model_id,
        base_model=args.base_model,
        base_revision=args.base_revision,
        device=args.device,
        runtime=args.runtime,
        frames=args.frames,
        episode_frames=args.episode_frames,
        cache_dir=args.cache_dir,
    )
    export = args.out_video is not None or args.out_gif is not None
    # Without an export, the representation need not keep the source frames.
    rep = pipe.observe(args.video, keep_frames=export)
    out = pipe.ask(rep, args.question, args.options, max_new_tokens=args.max_new_tokens)
    if export:
        export_comparison(
            out,
            out_video=args.out_video,
            out_gif=args.out_gif,
            fps=args.fps,
            panel_width=args.panel_width,
        )
    if args.out_json is not None:
        payload = dict(
            video=str(args.video),
            model=model_id,
            runtime=out.representation.runtime,
            frames_spec=out.representation.frames_spec,
            episode_frames=out.representation.episode_frames,
            question=out.question,
            mode=out.mode,
            answer=out.answer,
            visual_tokens=out.visual_tokens,
            options=out.options,
            option_labels=out.option_labels,
            option_logp_exact=out.option_logp_exact,
            token_ids=out.token_ids,
            fixations=[asdict(step) for step in out.fixations],
        )
        atomic_json(payload, args.out_json)
    answer = out.options[out.option_labels.index(out.answer)] if out.options else out.answer
    print(f"Answer ({out.mode}): {answer}")
    print(f"Observations: {len(out.fixations)} ({out.visual_tokens} visual tokens)")
    if args.out_video is not None:
        print(f"Video: {args.out_video}")
    if args.out_gif is not None:
        print(f"GIF: {args.out_gif}")
    if args.out_json is not None:
        print(f"JSON: {args.out_json}")


if __name__ == "__main__":
    main()
