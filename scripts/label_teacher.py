r"""Offline multimodal teacher labeling pipeline for Stage-2 Gaze Predictor supervision.

Constructs strictly causal frame packets (`pts <= current_time_seconds`, up to 3 history frames
capped at 768 px long side + 16,384-pixel uniform coarse reference), queries any OpenAI-compatible
multimodal `/v1/chat/completions` endpoint (e.g., local vLLM / SGLang Qwen3-VL-32B/72B, OpenAI,
or Gemini OpenAI-compatible endpoints), validates responses strictly against
`configs/teacher/schema.json`, quarantines invalid/unusable decisions into `masked_frames`,
maintains per-video atomic progress ledgers for `--resume`, and exports
`{labels.jsonl, candidates.jsonl, protocol.json}` ready for `scripts/data/build_predictor_split.py`.

    python -m scripts.label_teacher \
        --manifest data/raw/predictor_manifest.json \
        --media-root data/media \
        --base-url http://127.0.0.1:8000/v1 \
        --model Qwen/Qwen3-VL-32B-Instruct \
        --out runs/teacher_labels \
        --concurrency 8 --resume
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ocula.data.acquisition import load_acquisition_manifest
from ocula.teacher.client import TeacherClient, TeacherClientConfig
from ocula.teacher.export import (
    DEFAULT_PROMPT_PATH,
    DEFAULT_SCHEMA_PATH,
    export_teacher_dataset,
)
from ocula.teacher.packet import (
    DEFAULT_COARSE_PIXELS,
    DEFAULT_HISTORY_FRAMES,
    DEFAULT_MAX_LONG_SIDE,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, required=True, help="acquisition manifest JSON")
    parser.add_argument("--split", default="fit", help="manifest split to label (default: fit)")
    parser.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="base directory for relative media paths "
        "(falls back to OCULA_MEDIA_ROOT or data/media)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible API base URL (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="multimodal teacher model identifier (e.g. Qwen/Qwen3-VL-32B-Instruct)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the optional Bearer API key",
    )
    parser.add_argument(
        "--response-format",
        choices=("json_schema", "json_object"),
        default="json_schema",
        help="OpenAI-compatible structured output mode",
    )
    parser.add_argument(
        "--mode",
        choices=("pair", "single"),
        default="pair",
        help="decision target schedule: native pairs (2k+2, default) or every single frame",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="concurrent HTTP worker threads")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-request HTTP timeout (s)")
    parser.add_argument("--max-retries", type=int, default=3, help="retries for transient failures")
    parser.add_argument(
        "--retry-backoff", type=float, default=1.0, help="base exponential backoff delay (s)"
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=512, help="max response tokens")
    parser.add_argument(
        "--history-frames",
        type=int,
        default=DEFAULT_HISTORY_FRAMES,
        help="maximum causal history frames per packet (default: 3)",
    )
    parser.add_argument(
        "--max-long-side",
        type=int,
        default=DEFAULT_MAX_LONG_SIDE,
        help="maximum long side in pixels for history frames (default: 768)",
    )
    parser.add_argument(
        "--coarse-pixels",
        type=int,
        default=DEFAULT_COARSE_PIXELS,
        help="nominal pixel budget for uniform coarse reference (default: 16384)",
    )
    parser.add_argument("--decode-threads", type=int, default=1, help="PyAV decode thread count")
    parser.add_argument(
        "--prompt",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help="teacher system prompt file (default: configs/teacher/prompt.txt)",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="teacher JSON Schema file (default: configs/teacher/schema.json)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume unresolved decisions from per-video ledgers in --out",
    )
    parser.add_argument(
        "--validate-media",
        action="store_true",
        help="verify entry hashes and source media bytes before labeling each video",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="label only the first N videos (0 = all)"
    )
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_retries < 0:
        parser.error("--max-retries must be nonnegative")
    if not 1 <= args.history_frames <= 3:
        parser.error("--history-frames must be between 1 and 3")
    if min(args.max_long_side, args.coarse_pixels, args.decode_threads) < 1:
        parser.error("--max-long-side, --coarse-pixels, and --decode-threads must be positive")
    return args


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    manifest = load_acquisition_manifest(args.manifest)
    if args.split not in manifest["splits"]:
        raise ValueError(
            f"split {args.split!r} not found in {args.manifest}; "
            f"available: {sorted(manifest['splits'])}"
        )
    entries = list(manifest["splits"][args.split])
    if args.limit:
        entries = entries[: args.limit]

    system_prompt = args.prompt.read_text(encoding="utf-8")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    client = TeacherClient(
        TeacherClientConfig(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            response_format=args.response_format,
            concurrency=args.concurrency,
            timeout=args.timeout,
            max_retries=args.max_retries,
            retry_backoff=args.retry_backoff,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        ),
        system_prompt=system_prompt,
        schema=schema,
    )
    summary = export_teacher_dataset(
        entries,
        client,
        args.out,
        prompt_path=args.prompt,
        schema_path=args.schema,
        mode=args.mode,
        history_frames=args.history_frames,
        max_long_side=args.max_long_side,
        coarse_pixels=args.coarse_pixels,
        media_root=args.media_root,
        decode_threads=args.decode_threads,
        resume=args.resume,
        validate_media=args.validate_media,
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    main()
