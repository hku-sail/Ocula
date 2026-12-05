"""Train the Predictor on teacher labels (ocula/training/predictor.py).

python -m scripts.train_predictor --config configs/predictor/ranked_set.yaml --out RUN
    [--resume] [--compiled-flow] [key=value ...]
"""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch

from ocula.config import load_config
from ocula.runtime.flow import optimized_flow
from ocula.training.predictor import PredictorConfig, train_predictor


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="the run's YAML or JSON configuration, e.g. configs/predictor/ranked_set.yaml",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the run directory: new or empty unless --resume"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue the run in --out from its last.pt"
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
    config = load_config(PredictorConfig, args.config, args.overrides)
    if args.media_root is not None:
        config.media_root = str(args.media_root)
    with optimized_flow() if args.compiled_flow else nullcontext() as flow:
        train_predictor(config, args.out, resume=args.resume, stop_after=args.stop_after)
    if args.compiled_flow:
        print(json.dumps(dict(compiled_flow_final=flow.stats)), flush=True)


if __name__ == "__main__":
    main()
