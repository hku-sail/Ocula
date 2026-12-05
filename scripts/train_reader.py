r"""Train the Reader's vision LoRA on foveated reads (ocula/training/reader.py), or score
a saved adapter on the fixed development reads.

python -m scripts.train_reader --config configs/reader/warp.yaml --out RUN [--resume] [--compiled-flow]
    [key=value ...]
python -m scripts.train_reader --config configs/reader/warp.yaml --out EVAL --eval-only \
    [--vision-lora VISION.pt]

It sets deterministic algorithms (with cuBLAS's fixed workspace), deterministic cuDNN and one
intra-op thread per process.
"""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch

from ocula.config import load_config
from ocula.runtime.flow import optimized_flow
from ocula.training.reader import ReaderConfig, evaluate_reader, train_reader


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="the run's YAML or JSON configuration, e.g. configs/reader/warp.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the run directory: new or empty unless --resume (--eval-only writes its scores here)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue the run in --out from its last.pt"
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="score the fixed development reads"
    )
    parser.add_argument(
        "--vision-lora", type=Path, help="with --eval-only: a vision adapter (none: the base)"
    )
    parser.add_argument(
        "--stop-after", type=int, default=0, help="stop after this step (smoke tests)"
    )
    parser.add_argument(
        "--compiled-flow", action="store_true", help="the compiled warp flow, checked first"
    )
    parser.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="base directory for relative media paths in the manifest "
        "(falls back to OCULA_MEDIA_ROOT or data/media)",
    )
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = load_config(ReaderConfig, args.config, args.overrides)
    if args.media_root is not None:
        config.media_root = str(args.media_root)
    if args.eval_only and (args.resume or args.stop_after):
        parser.error("--eval-only cannot be combined with --resume or --stop-after")
    if not args.eval_only and args.vision_lora is not None:
        parser.error("--vision-lora needs --eval-only")
    with optimized_flow() if args.compiled_flow else nullcontext() as flow:
        if args.eval_only:
            evaluate_reader(config, args.out, vision_lora_path=args.vision_lora)
        else:
            train_reader(config, args.out, resume=args.resume, stop_after=args.stop_after)
    if args.compiled_flow:
        print(json.dumps(dict(compiled_flow_final=flow.stats)), flush=True)


if __name__ == "__main__":
    main()
