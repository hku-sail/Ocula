"""Train the three-camera gaze adapter from a dense manifest with torchrun."""

import argparse
from pathlib import Path

from ocula.config import load_config
from ocula.models.qwen3 import load_qwen3, weights_identity
from ocula.robotics.adaptation import AdaptationConfig, initialize, train
from ocula.robotics.data import GazeDataset
from ocula.utils import distributed_run, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gaze-manifest", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--copy-dir", type=Path, help="optional internal Copy pair (unreleased)")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(AdaptationConfig, args.config, args.set)
    with distributed_run(args.out, resume=args.resume) as (rank, world, device):
        seed_everything(cfg.seed)
        dataset = GazeDataset(args.gaze_manifest, args.media_root)
        identity = weights_identity(args.base_model)
        backbone, _ = load_qwen3(args.base_model, device)
        model = initialize(backbone, identity, cfg, args.copy_dir)
        train(model, dataset, args.out, resume=args.resume, rank=rank, world=world)


if __name__ == "__main__":
    main()
