# Changelog

## v1.1.0

- Added three-camera gaze adaptation, two 112.5k-step policy recipes and portable
  Ocula-VLA exports with action statistics.
- Added sharded optimizer checkpoints with coordinated recovery, signal-aware
  Slurm training and worker-side resizing after native resolution checks.
- Added a Torch-free RoboTwin Classic client, a policy server, resumable evaluation
  and paired comparisons against a fixed episode manifest.
- Kept the video API and CLI fully backward compatible with v1.0. The existing
  video recipes, weights and golden reference remain unchanged. One distribution
  provides the `ocula` and `ocula_vla` packages. Install the `vla` extra for robotics.

See the [robotics guide](docs/robotics.md) for data formats and hardware measurements.
