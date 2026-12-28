# Robotics with Ocula-VLA

Run these examples from the source checkout, which contains the YAML recipes.
Install `python -m pip install -e ".[vla]"` in the policy environment.
Set `BASE` to your local Qwen3-VL-4B-Instruct directory and supply your own
demonstrations and gaze labels. v1.1.0 does not include robotics weights.

## Architecture & Package Boundaries

Dependencies point left along the following path.

```text
ocula  ←  ocula.robotics  ←  ocula_vla  ←  integrations.robotwin
```

`ocula.robotics` adds three-view acquisition and exports a matched vision adapter
and gaze predictor. `ocula_vla` adds the action head, normalization, co-training
and stateful inference. A plain `import ocula_vla` defers importing Torch.

The RoboTwin client runs from the checkout under Python 3.10 without Torch. It
sends RGB views in `cam_high`, `cam_left_wrist`, `cam_right_wrist` order. Call
`policy.reset(instruction)` once per episode. Pass the cumulative number of
executed actions to `policy.step`. The first observation has zero
executed actions. Update gaze every nine actions and replan after 36 of the 50
predicted actions. Simulation pauses during inference.

## Data & Manifest Schemas

**Gaze.** A minimal `gaze_manifest.json` points to media and a JSONL file relative
to the manifest. The optional `trajectories.sha256` checks the JSONL bytes.

```json
{"data_root":"media","trajectories":{"path":"gaze.jsonl"}}
```

Each trajectory line describes one episode. This example omits unlabeled points.

```json
{"split":"Clean","task":"lift_pot","episode_index":0,"length":19,"gaze_split":"train","complete_camera_parent":true,"cameras":{"cam_high":{"video":"high.mp4","frames":{"9":{"x":0.4,"y":0.5}}},"cam_left_wrist":{"video":"left.mp4","frames":{}},"cam_right_wrist":{"video":"right.mp4","frames":{}}}}
```

Use `Clean` and `Randomized` suites. Keep the gaze partition (`train`, `val`,
`dev` or `test`) separate from the suite. Only complete camera groups enter gaze
training. Frame 0 provides context. Labels use positive multiples of nine below
`length`, with x and y in [0, 1]. Omit missing labels. The recipes check native
`source_hw: [720, 960]` before resizing to `input_resize_hw: [960, 960]`.
Both shapes are height first. Supply training data in both suites and held-out
validation episodes. Gaze adaptation selects `best` using labeled windows from
all non-training partitions, including `test`. It uses all eligible Clean episodes
and up to two Randomized episodes per task. Keep any independent blind test set
out of this manifest.

**Actions.** Each entry in `demo.json` joins the gaze records by suite, task and
episode index. Video and Parquet paths are relative to `data_root`.

```json
{"data_root":"media","episodes":[{"dataset":"Clean/lift_pot","episode_index":0,"length":19,"videos":{"cam_high":"high.mp4","cam_left_wrist":"left.mp4","cam_right_wrist":"right.mp4"},"parquet":"demo.parquet","tasks":{"0":"Lift the pot."}}]}
```

Store one row per action with a 14-element `action` and a `task_index` that maps
to an instruction in `tasks`. Each sampled anchor starts a 50-row action chunk.
Mask the padded tail. Only the training gaze partition supplies auxiliary targets.

Fit statistics on real rows before padding. `q99` uses the 1st and 99th percentiles
of complete demonstrations. `min_max` uses extrema and includes action rows marked
`complete_camera_parent: false` in the statistics only. Joint values can exceed
the normalized range. Grippers at zero-based indices 6 and 13 use a strict
`> 0.49` threshold. Keep `dataset_statistics.json` with the exported policy.

## Gaze adaptation (192 tokens across 3 views × 64)

The default initialization creates fresh adapters and a gaze predictor. Copy is
an optional internal initialization and has not been released. The
[adaptation recipe](../configs/robotics/gaze_adaptation.yaml) uses 3,000 updates,
a global batch of 16 and vision blocks 9–14. Its gaze loss is Σ(wℓ)/Σw over valid
targets, with weight 1.5 for each wrist view and 1 for the high view.

This example starts one process. The reference run uses eight GPUs.

```bash
python -m scripts.train_gaze_adaptation \
  --config "configs/robotics/gaze_adaptation.yaml" --base-model "$BASE" \
  --gaze-manifest "gaze_manifest.json" --out "runs/gaze"
```

`EXPORTS.json` records a step, reader and predictor for each of `best` and `final`.
Use the pair from a single entry. Policy co-training defaults to `best`.

Gaze adaptation changes which parameters train across phases. DDP can warn about
`find_unused_parameters=True` when an update happens to use all parameters.
Keep the flag enabled for updates that use a subset.

Add `--resume` with the same output directory to reload `last.pt`. A stop request
finishes the current update and saves before validation. If `evaluated` is false
at a scheduled or final validation step, resume scores that step first, updates
`best` on improvement, exports `final` at the last step and marks the step evaluated.

## Policy co-training (112.5k steps)

Choose [q99](../configs/robotics/policy_cotrain_q99.yaml) or
[min_max](../configs/robotics/policy_cotrain_min_max.yaml). Use separate output
directories. Set `GPUS_PER_NODE` to the number of allocated GPUs on this node.
Both recipes use 3,750 warmup steps, eight windows per device and
two action anchors per window of up to 16 observations.

```bash
export TMPDIR="/tmp"
torchrun --nproc-per-node="$GPUS_PER_NODE" -m scripts.train_vla \
  --config "configs/robotics/policy_cotrain_q99.yaml" --base-model "$BASE" \
  --exports "runs/gaze/EXPORTS.json" --manifest "demo.json" \
  --gaze-manifest "gaze_manifest.json" --out "runs/q99"
```

PyTorch 2.8 accepts the command above. Its default launcher grace period can
expire before a checkpoint finishes. For scheduled stops, use the single-node
Slurm example below. Set `BASE` in the submission environment, adjust the GPU
and CPU requests to your site and submit from the checkout. Give each job its
own rendezvous port and output directory. Use a shared directory for all ranks.

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=256G
#SBATCH --signal=B:USR1@300
set -eu
export TMPDIR=/tmp OMP_NUM_THREADS=1
export MASTER_ADDR="$(hostname)"
export MASTER_PORT=$((15000 + SLURM_JOB_ID % 17000))

# B: targets only the batch shell. Forward the warning to the training step.
RANK_PIDS="$(mktemp -d "$TMPDIR/ocula.XXXXXXXX")"
export RANK_PIDS
forward_stop() {
  for file in "$RANK_PIDS"/*.pid; do
    if [[ -s "$file" ]]; then
      kill -USR1 "$(cat "$file")" || true
    fi
  done
}
trap forward_stop USR1
trap 'rm -f "$RANK_PIDS"/*.pid && rmdir "$RANK_PIDS"' EXIT
srun --kill-on-bad-exit=1 bash -c '
  echo "$$" > "$RANK_PIDS/$SLURM_PROCID.pid"
  exec python -m scripts.train_vla "$@"
' train \
  --config "configs/robotics/policy_cotrain_q99.yaml" --base-model "$BASE" \
  --exports "runs/gaze/EXPORTS.json" --manifest "demo.json" \
  --gaze-manifest "gaze_manifest.json" --out "runs/q99" "$@" &
launcher=$!
# A trapped warning interrupts wait. Wait again while the step is alive.
until wait "$launcher"; do
  kill -0 "$launcher" 2>/dev/null || { wait "$launcher"; exit; }
done
```

The [Slurm warning](https://slurm.schedmd.com/sbatch.html#OPT_signal)
interrupts `wait`. The trap forwards USR1 to each local training rank and the
loop collects the launcher's exit status. Reserve enough time
for the rest of an update, storage and worker shutdown. Confirm the site's
preemption policy separately. The scheduled warning is tied to the time limit.
On launchers listing the option in `torchrun --help`, `--shutdown-timeout=180`
is an optional example. Use the same PyTorch installation for launcher and ranks.
Only resume from a published `last.pt` with all its referenced shards.

The total loss adds 0.1 times the gaze loss to the masked action loss. Co-training
divides Σ(wℓ) by the global number of valid points, preserving the wrist multiplier.
With no valid points, the predictor learning rate is zero for that step. Training
keeps FP32 master weights and uses BF16 autocast on CUDA. `export_policy` defaults
to BF16. Use `--export-dtype float32` for a full-precision release. Intermediate
exports go to `policy-<step>` and the final export to `policy`.

**Memory and restart.** For 80 GB H100s, start with `gaze_vision_checkpointing: true`
and `shard_optimizer_state: true`. Confirm memory headroom on your workload.
With sharding enabled across ranks, each rank writes `optim_step{n}_rank{rank}.pt`
while rank 0 also writes the model. Once all writes succeed, rank 0 atomically
replaces `last.pt`. Only then can ranks remove earlier shards. Keep `last.pt`
and every shard for its step together. A missing, corrupt or wrong-step shard
stops recovery on all ranks. A single rank or disabled sharding stores the
optimizer inside `last.pt`.

Use `--resume` with the same world size, sharding mode, data, initialization and
numerical recipe. Worker count, prefetch depth and activation checkpointing can
change. Training ranks handle SIGTERM or SIGUSR1 at an update
boundary. DataLoader workers move into separate process groups. Allow time for
the current step and all checkpoint writes before a forced shutdown.

Workers check native dimensions and resize each distinct frame before transfer.
At 960 × 960, RGB frames occupy one third more space than at 720 × 960.
Set **TMPDIR to a short local path** such as `/tmp` on each node. Long paths
can exceed the Unix socket path limit when workers share tensors.
Reserve sufficient **/dev/shm** for `num_workers: 8` and
`prefetch_factor: 3` per rank. Reduce these settings if shared memory is tight.
Keep the checkpoint directory visible to every rank. Training metadata
(`recipe.json` and `dataset_statistics.json`) uses mode 0644 subject to the
process umask.

## RoboTwin Classic Integration & Paired Evaluation

For [Table 4](../README.md#closed-loop-manipulation-on-robotwin), we evaluated one
checkpoint per policy at 112,500 steps with matched initial seeds. We reused the
baseline instruction when logged and otherwise sampled an instruction for that
task, so wording could differ. For new paired runs, use the same five-field
manifest for both policies to fix the instruction as well as the seed.

Pin RoboTwin Classic `stable_2.0` at `13c3c47` or the classic revision `c3ddfa8`.
Check for `script/eval_policy.py`. Install simulator dependencies in the existing
RoboTwin/SAPIEN environment. Set absolute paths for both interpreters and roots.

Create `episode_manifest.jsonl` before running either policy. Write one JSON
object per line with the task name, split, zero-based episode ID, fixed seed
and exact instruction. Use unique seeds within each task and split. For example,

```json
{"task":"lift_pot","split":"clean","episode_id":0,"seed":1042,"instruction":"Lift the pot."}
```

A full run needs 50 tasks × two splits (`clean`, `random`) × IDs 0–99. For a
smaller manifest pass `--subset` to both evaluation and reporting. Set `POLICY`
to a local export and use a separate output directory for each policy.

```bash
"$SIM_PYTHON" -m pip install -r "integrations/robotwin/requirements-sim.txt"
"$POLICY_PYTHON" -m scripts.eval_robotwin \
  --policy-python "$POLICY_PYTHON" --sim-python "$SIM_PYTHON" \
  --robotwin-root "$ROBOTWIN_ROOT" --policy "$POLICY" --gpus 0,1 \
  --manifest "episode_manifest.jsonl" --output "results/run"
```

Once both runs finish, pair their journals with the same manifest.

```bash
"$POLICY_PYTHON" -m scripts.tools.robotwin_report \
  "results/baseline/episodes.jsonl" "results/run/episodes.jsonl" \
  --manifest "episode_manifest.jsonl" > "comparison.json"
```

The launcher starts its own servers. For a standalone client check, run
`python -m scripts.serve_vla --policy "$POLICY" --device cuda:0 --port 8765`.
See the [integration guide](../integrations/robotwin/README.md) for retry and
subset rules.

Preserve the same environment across arms, including cameras, resolution, action space,
timing and simulator revision. Keep method fields consistent within each arm.
They may differ across arms for non-gaze baselines or normalization and protocol
ablations. Supply only verified metadata. Never replace a rejected seed. Use
`--allow-excluded-expert-rejects` only to exclude the union of reported rejections
from both arms and disclose the resulting denominator.

## Hardware measurements

The reference recipes use **8 GPUs for gaze adaptation** (global batch 16)
and **16 H100s for policy co-training** (eight windows per GPU, 128 globally).
The single-node example above illustrates stop handling.

The measurements below come from a pre-release revision before the final
inference, checkpoint and worker cleanup changes. We ran 4B q99 on **two 80 GB H800s**
with PyTorch 2.8.0, CUDA 12.8 and `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1`.
It used a 20-update gaze export and three Clean demonstrations with an
action-only substitute for the second group. The run stopped after ten updates.

| Measurement | Result |
| --- | --- |
| Rank 0 mean, updates 2 and 4–10, excluding checkpoint I/O | 30.53 s/update |
| Concurrent model and optimizer save | 46.39 s |
| Direct USR1 after update 3 to clean exit | 53.93 s, resumed at update 4 |
| Peak GPU memory | 74.97 GiB allocated, 75.26 GiB reserved |
| Peak host RSS per rank / sampled shared memory across both ranks | 36.1 GiB / 24.0 GiB |

At 30.53 s per update, 112,500 updates take **about 40 days** before I/O and
interruptions. With fixed steps and batch per GPU, adding GPUs increases the
global batch and leaves the work per GPU unchanged. Budget the same time per
step until measured on the target system. Communication overhead can vary.

The resumed and continuous GPU runs differed by up to 2.07e-6 in FP32 weights.
Loss already differed before signal delivery. Full-50 evaluation, H100 throughput
and end-to-end SAPIEN validation remain open.
