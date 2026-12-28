"""Train a policy from paired gaze adaptation exports with torchrun."""

import argparse
from pathlib import Path

from ocula.config import load_config
from ocula.models.qwen3 import load_qwen3, weights_identity
from ocula.utils import distributed_run, seed_everything
from ocula_vla.training.cotrain import CoTrainingConfig, initialize, train, validate_export
from ocula_vla.training.data import Demonstrations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--export-tag", choices=["best", "final"], default="best")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--export-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--base-model-id", help="base identifier recorded in the policy")
    parser.add_argument("--base-revision", help="base revision recorded with the identifier")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="demonstration manifest with episodes, cameras and Parquet paths",
    )
    parser.add_argument("--gaze-manifest", type=Path, help="omit to train on actions alone")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    validate_export(args.export_dtype, args.base_model_id, args.base_revision)
    cfg = load_config(CoTrainingConfig, args.config, args.set)
    with distributed_run(args.out, resume=args.resume) as (rank, world, device):
        seed_everything(cfg.seed)
        dataset = Demonstrations(
            args.manifest, cfg, gaze_manifest=args.gaze_manifest, media_root=args.media_root
        )
        identity = weights_identity(args.base_model)
        backbone, processor = load_qwen3(args.base_model, device)
        model = initialize(backbone, processor, identity, args.exports, cfg, tag=args.export_tag)
        train(
            model,
            dataset,
            args.out,
            resume=args.resume,
            rank=rank,
            world=world,
            export_dtype=args.export_dtype,
            base_model_id=args.base_model_id,
            base_revision=args.base_revision,
        )


if __name__ == "__main__":
    main()
