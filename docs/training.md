# Two-Stage Training Guide

For gaze adaptation and policy co-training, see [Robotics](robotics.md).

Ocula trains the visual encoder and recurrent gaze predictor in two sequential stages while keeping the Qwen3-VL language model frozen throughout:

1. **Stage 1 — Visual LoRA Reader (`scripts/train_reader.py`)**: adapts every Qwen3-VL visual block (27 on `8B`, 24 on `4B`) and the DeepStack mergers to foveated inputs using rank-32 LoRA (`lora_alpha = 64`, giving a scale of 2) and multiple-choice video QA at $\alpha \in \{0.43, 0.60\}$.
2. **Stage 2 — Recurrent Gaze Predictor (`scripts/train_predictor.py`)**: freezes the adapted visual encoder and trains `GazePredictor` (`2.72M` parameters on `8B`, `2.59M` on `4B`) on offline ranked teacher candidates along closed-loop native-pair episodes, decaying teacher forcing linearly to zero.

Both stages of the paper's `8B` model ran on four NVIDIA L20X GPUs ([paper, Appendix A.4](https://arxiv.org/html/2612.02359v1#A1.SS4)).

---

## 1. Official Training Dataset (`Ocula-ASP/Ocula-Train`) & Portable `--media-root`

Stage-1 and Stage-2 manifests, execution placement ledgers, and ranked offline teacher gaze annotations (`388,173` labeled native-pair decisions across `9,003` manifest clips from `8,998` distinct source videos, transitively isolated from Core8) are hosted on Hugging Face at [`Ocula-ASP/Ocula-Train`](https://huggingface.co/datasets/Ocula-ASP/Ocula-Train). Source videos are not redistributed; download them from their upstream providers and mount them once under `data/media/` (or any directory passed via `--media-root` / `OCULA_MEDIA_ROOT`).

### 1.1 Download & Decompress Annotations

```bash
# Download the official Ocula-Train annotation bundle
hf download Ocula-ASP/Ocula-Train --repo-type dataset --local-dir data/ocula_train

# Decompress all .zst manifests, placements, and teacher labels in place (requires zstd)
find data/ocula_train -name "*.zst" -exec zstd -d --keep {} +
```

After decompression, the directory layout is:

```text
data/ocula_train/
├── stage1_reader/
│   ├── reader_clean.json           # 13,091 fit + 64 reader_fit_dev entries (142,108 train QAs)
│   └── placements/
│       ├── fit.jsonl               # 13,091 centre-warp execution placement trajectories
│       └── dev.jsonl               # 64 validation placement trajectories
├── stage2_predictor/
│   ├── protocol.json               # Teacher protocol (prompt, schema and request settings)
│   ├── dev_roster.json             # 64 held-out DEV parent-isolated entries
│   ├── fit/{manifest.json,labels.jsonl,candidates.jsonl}   # 8,939 entries / 385,246 decisions
│   └── dev/{manifest.json,labels.jsonl,candidates.jsonl}   # 64 entries / 2,927 decisions
└── viewer/
    └── stage2_ranked_gaze.parquet  # 388,173 labeled decisions (HF Dataset Viewer table)
```

### 1.2 Upstream Video Layout (`--media-root` / `OCULA_MEDIA_ROOT`)

Every entry in `Ocula-ASP/Ocula-Train` records its source video's relative path and byte count, and the byte count is checked before decoding. Relative paths resolve in the following priority order (`ocula.data.acquisition.resolve_media`):

1. Explicit `--media-root PATH` (or `media_root=PATH` in YAML / CLI overrides),
2. Environment variable `OCULA_MEDIA_ROOT`,
3. Current working directory (if the relative path exists there),
4. Default `data/media/`.

For LLaVA-Video, extract the video shards under their original duration directories, `0_30_s_youtube_v0_1/` and `30_60_s_youtube_v0_1/`, preserving the directories inside each archive. Link their common parent as `llava_video`. For NExT-QA, link the directory containing `NExTVideo/`. Unzip Perception Test’s `train_videos.zip` into `Perception-Test/train/` so it contains `videos/`.

| Source Key | Stage | Official Upstream Source | Expected Relative Path under `--media-root` |
| --- | --- | --- | --- |
| `llava_video` | Stage 1 & 2 | [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) (`0_30_s` & `30_60_s` YouTube subsets) | `llava_video/{0_30_s,30_60_s}_youtube_v0_1/liwei_youtube_videos/videos/youtube_video_2024/ytb_*.mp4` |
| `nextqa` | Stage 1 & 2 | [NExT-QA](https://github.com/doc-doc/NExT-QA) (`NExTVideo` official training videos) | `nextqa/NExTVideo/<shard>/<video_id>.mp4` |
| `perception_test` | Stage 1 & 2 | [Perception Test](https://github.com/google-deepmind/perception_test) (official training videos) | `perception_test/videos/video_<id>.mp4` |
| `vicas` | Stage 1 only | [ViCaS preprocessed videos](https://huggingface.co/datasets/kumuji/ViCaS) and [ST-Evidence-Instruct QA](https://huggingface.co/datasets/Salesforce/ST-Evidence-Instruct) | `vicas/{videos,videos2,videos3}/<filename>.mp4` |
| `motionbench_caption` | Stage 2 only | [MotionBench](https://huggingface.co/datasets/zai-org/MotionBench) (`MotionBenchCaption-train`) | `motionbench_caption/videos/<video_id>.mp4` |

```bash
mkdir -p data/media
ln -s /path/to/LLaVA-Video-178K                     data/media/llava_video
ln -s /path/to/NExT-QA                              data/media/nextqa
ln -s /path/to/Perception-Test/train                data/media/perception_test
ln -s /path/to/kumuji-ViCaS                         data/media/vicas
ln -s /path/to/MotionBench/MotionBenchCaption-train data/media/motionbench_caption
```

*(Alternatively, export `OCULA_MEDIA_ROOT=/path/to/media` or pass `--media-root /path/to/media` to `scripts/train_reader.py`, `scripts/train_predictor.py`, `scripts/evaluate.py`, `scripts/export_gaze.py`, `scripts/label_teacher.py`, or `scripts/data/build_predictor_split.py`.)*

---

## 2. Building Custom Splits & Self-Labeling with an Offline Teacher

The official `Ocula-ASP/Ocula-Train` release (§1) is the supported training input; this section records how it was derived, for building custom splits. The builders start from raw acquisition manifests (`data/raw/*`) that no script in this repository writes: plan each entry with `ocula.data.acquisition.plan_episode_acquisition`.

Both training stages consume acquisition manifests sampled on the stride-one `0.3 s` observation clock (`nominal_dt = 0.6 s` per consecutive native frame pair; validated by `ocula/data/acquisition.py` and `ocula/data/pairs.py`). The placement derivation reads only manifests and ledgers. It can run before mounting any video files.

### 2.1 Stage-1 Reader Manifest & Centre-Warp Placement Ledgers

1. **Clean QA training records** while preserving source clocks, evaluation splits, and schedules:
   ```bash
   python -m scripts.data.build_clean_reader_manifest \
     --source data/raw/reader_manifest.json \
     --out data/reader_clean.json \
     --audit data/reader_clean_audit.json
   ```
2. **Derive centre-warp placement ledgers** (`data/placements/{fit,dev}.jsonl`) from uniform-reset trajectory ledgers so each 16-pair episode starts with an explicit centered warp (`x=0.5, y=0.5, g=0.0`) while retaining subsequent fixations:
   ```bash
   python -m scripts.data.derive_warp_placements \
     --source data/raw/placements_fit_uniform.jsonl \
     --manifest data/reader_clean.json \
     --split fit \
     --out data/placements/fit.jsonl

   python -m scripts.data.derive_warp_placements \
     --source data/raw/placements_dev_uniform.jsonl \
     --manifest data/reader_clean.json \
     --split reader_fit_dev \
     --out data/placements/dev.jsonl
   ```

### 2.2 Generating Teacher Labels (`scripts/label_teacher.py`)

The Stage-2 labels released in `Ocula-Train` were produced with GPT-6.1-Sol as the offline teacher ([paper, Appendix A.3](https://arxiv.org/html/2612.02359v1#A1.SS3)). The commands below run the same protocol against any OpenAI-compatible endpoint.

Stage-2 supervision comes from an offline multimodal teacher that ranks 1–3 evidence-bearing source coordinates for the next frame pair using strictly causal history (up to 3 frames at `pts <= current_time_seconds`, capped at `768 px` long side, plus one `16,384`-pixel uniform coarse reference of the latest frame — zero future frames, questions, or student trajectories). See [`configs/teacher/README.md`](../configs/teacher/README.md) for the exact prompt (`configs/teacher/prompt.txt`) and JSON Schema (`configs/teacher/schema.json`).

`scripts/label_teacher.py` (`ocula/teacher/`) requires **zero extra third-party dependencies** (built on stdlib `urllib.request`, `ssl`, `concurrent.futures` + pure-Python schema validation) and works with any OpenAI-compatible multimodal `/v1/chat/completions` server:

```bash
# Example A: Local vLLM / SGLang server (e.g., Qwen/Qwen3-VL-32B-Instruct or 72B)
python -m scripts.label_teacher \
  --manifest data/raw/predictor_manifest.json \
  --media-root data/media \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-VL-32B-Instruct \
  --response-format json_schema \
  --concurrency 8 \
  --resume \
  --out runs/teacher_labels

# Example B: OpenAI or Gemini OpenAI-compatible API
export OPENAI_API_KEY="sk-..."
python -m scripts.label_teacher \
  --manifest data/raw/predictor_manifest.json \
  --media-root data/media \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o \
  --api-key-env OPENAI_API_KEY \
  --response-format json_schema \
  --concurrency 8 \
  --resume \
  --out runs/teacher_labels
```

- Pass `--response-format json_object` for servers that do not support strict `json_schema` decoding.
- The exporter masks malformed or explicitly unusable responses and records the reason. A split for training requires at least one valid labeled decision per video.
- If a request fails after its transport retries, the export stops. Run the same command with `--resume` to reuse successful or explicitly masked decisions from the per-video ledger and request the unfinished frames. Resume checks the acquisition entry and teacher request settings before reusing a ledger. Once all videos are complete, `labels.jsonl`, `candidates.jsonl` and `protocol.json` are ready for the split builder.

### 2.3 Stage-2 Predictor FIT/DEV Split & Core8 Isolation

`scripts/data/build_predictor_split.py` constructs `data/predictor/{fit,dev}/{manifest.json,labels.jsonl,candidates.jsonl}` (`8,939` entries / `385,246` labeled pair decisions in `fit` and `64` videos / `2,927` decisions across `4` sources in `dev` for the paper release):

- **Transitive Core8 exclusion**: every candidate training video is checked against all 8 Core8 benchmark manifests (`--core8 data/core8/manifests`). `--core8-media-root` can select a separate mount for relative benchmark entries and defaults to `--media-root`. Any entry sharing either a `parent` identifier or a resolved underlying media file (including TAR byte slices) with a Core8 clip—closed transitively across aliases—is removed before splitting.
- **Label & ranked-candidate validation**: verifies pair timing against `episode_frames = 16`, validates the semantic label protocol (`ocula/data/semantic_gaze.py`), and enforces 1–3 finite in-frame candidates `(x, y, importance, changing)` sorted by non-increasing importance with top candidate matching the primary label.

```bash
python -m scripts.data.build_predictor_split \
  --manifest data/raw/predictor_manifest.json \
  --labels runs/teacher_labels/labels.jsonl \
  --candidates runs/teacher_labels/candidates.jsonl \
  --label-protocol runs/teacher_labels/protocol.json \
  --media-root data/media \
  --core8 data/core8/manifests \
  --sources llava_video motionbench_caption nextqa perception_test \
  --dev-per-source 16 \
  --seed 47 \
  --out data/predictor
```

*(Pass `--dev-roster data/ocula_train/stage2_predictor/dev_roster.json` instead of `--dev-per-source 16` to reproduce the exact frozen 64-video DEV split.)*

---

## 3. Stage 1: Visual LoRA Reader (`scripts/train_reader.py`)

[`configs/reader/warp.yaml`](../configs/reader/warp.yaml) defines the Stage-1 recipe:

- **Schedule**: `5,188` updates at `batch_videos: 16` (`4` questions per video sharing one visual forward), traversing the QA schedule twice so each question group is trained once at $\alpha = 0.43$ and once at $\alpha = 0.60$.
- **Trajectories**: `initial_read: centre_warp`, `trajectory_chunk: 16`, stored trajectories with probability `0.8` and random gaze with probability `0.2` (`trajectory_random_probability: 0.2`).
- **Optimization**: AdamW (`lr_vision: 5e-5`, `weight_decay: 0.01`, `warmup_steps: 200`, cosine decay to `min_lr_ratio: 0.1`, `grad_clip: 1.0`) on rank-32 LoRA (`vision_lora_alpha: 64`) with deterministic algorithms enabled.

Launch single-GPU or multi-GPU data-parallel training against the unpacked `Ocula-ASP/Ocula-Train` bundle (`batch_videos` must be divisible by `WORLD_SIZE`; `--compiled-flow` enables Numba-accelerated Moser warps verified against NumPy on the first call):

```bash
torchrun --nproc_per_node=4 -m scripts.train_reader \
  --config configs/reader/warp.yaml \
  --out runs/reader \
  --media-root data/media \
  --compiled-flow \
  manifest=data/ocula_train/stage1_reader/reader_clean.json \
  trajectory_labels=data/ocula_train/stage1_reader/placements/fit.jsonl \
  eval_reads='[{name: warp_043, alpha: 0.43, trajectory: true, label_set: data/ocula_train/stage1_reader/placements/dev.jsonl}, {name: warp_050, alpha: 0.50, trajectory: true, label_set: data/ocula_train/stage1_reader/placements/dev.jsonl}, {name: warp_060, alpha: 0.60, trajectory: true, label_set: data/ocula_train/stage1_reader/placements/dev.jsonl}]'
```

*(If you symlink `data/ocula_train/stage1_reader/reader_clean.json` → `data/reader_clean.json` and `data/ocula_train/stage1_reader/placements` → `data/placements`, the default paths in `configs/reader/warp.yaml` work directly with no overrides.)*

Checkpoints are written atomically to `runs/reader/`:

- `vision_lora_step0005188.pt` (final step checkpoint; copy or symlink to `runs/reader/vision_lora.pt` for Stage 2, or pass `vision_lora=runs/reader/vision_lora_step0005188.pt`),
- `best_vision_lora.pt` and `best.json` (selected on `reader_fit_dev` across `warp_043`, `warp_050`, `warp_060`),
- `last.pt`, `config.json`, and `status.json`.

To score a saved adapter (or the unadapted base model when `--vision-lora` is omitted) on the fixed development reads without training:

```bash
python -m scripts.train_reader \
  --config configs/reader/warp.yaml \
  --out runs/reader_dev_eval \
  --media-root data/media \
  --eval-only \
  --vision-lora runs/reader/vision_lora_step0005188.pt
```

---

## 4. Stage 2: Recurrent Gaze Predictor (`scripts/train_predictor.py`)

[`configs/predictor/ranked_set.yaml`](../configs/predictor/ranked_set.yaml) trains `GazePredictor` on the frozen Stage-1 visual encoder (`reader_outputs = False`, no language-model forwards):

- **Sensor & episodes**: `sensor: {pixels: 16384, alpha: 0.43, radius: 0.1}`, `initial_read: centre_warp`, `episode_frames: 16`, `nominal_dt: 0.6`, deterministic `window_sampling: cycle`, `hflip: 0.5`.
- **Architecture**: `tap_blocks: [14, 8]`, `predictor_dim: 256`, `predictor_heads: 8` (`4` memory slots, `8×8` decaying visit map with `4.0 s` half-life).
- **Ranked-candidate objective**: `candidate_objective: ranked_set`, `sft_routing_target: cell`, `rollout_mode: greedy`, `steps: 10000`, `batch_videos: 16`, `lr: 1e-4`, `weight_decay: 0.01`, and teacher-forcing probability decaying linearly from `0.5` to `0.0` over the first `5,000` updates (`pair_teacher_forcing_decay_steps: 5000`).

```bash
torchrun --nproc_per_node=4 -m scripts.train_predictor \
  --config configs/predictor/ranked_set.yaml \
  --out runs/predictor \
  --media-root data/media \
  --compiled-flow \
  manifest=data/ocula_train/stage2_predictor/fit/manifest.json \
  labels=data/ocula_train/stage2_predictor/fit/labels.jsonl \
  candidates=data/ocula_train/stage2_predictor/fit/candidates.jsonl \
  dev_manifest=data/ocula_train/stage2_predictor/dev/manifest.json \
  dev_labels=data/ocula_train/stage2_predictor/dev/labels.jsonl \
  dev_candidates=data/ocula_train/stage2_predictor/dev/candidates.jsonl \
  vision_lora=runs/reader/vision_lora_step0005188.pt
```

*(If you symlink `data/ocula_train/stage2_predictor` → `data/predictor`, the default paths in `configs/predictor/ranked_set.yaml` work with only `vision_lora=...`.)*

`runs/predictor/` records `step0010000.pt` (plus retained milestones `2500`, `5000`, `7500`), autonomous DEV evaluations under `runs/predictor/eval/step*.json`, `last.pt`, `config.json`, and `status.json`. Each Predictor checkpoint records the base model and the Stage-1 adapter it was trained with; loading it with a different adapter fails.

To run your checkpoints with `OculaPipeline.from_pretrained(path)` or `python -m scripts.demo --model path`, put the Stage-1 adapter and the chosen Predictor checkpoint in one directory as `vision_lora.pt` and `predictor.pt`. Pass the base model as `base_model=...` (`--base-model`), or name it in an optional `path/config.json` as `{"base_model": ..., "base_revision": ...}`; otherwise the pipeline downloads the official Qwen3-VL-8B or 4B base that matches the predictor's width.

---

## 5. Adapting Other Backbones (e.g., `Qwen3-VL-4B-Instruct`)

`Qwen3-VL-8B-Instruct` and `Qwen3-VL-4B-Instruct` share the same visual interface ($2 \times 2$ spatial merging and three DeepStack outputs) but differ in tower size: `8B` has 27 vision blocks of width `1,152` (DeepStack at blocks `[8, 16, 24]`), while `4B` has 24 blocks of width `1,024` (DeepStack at blocks `[5, 11, 17]`). The gaze predictor taps blocks 14 and 8 on both. To train the lightweight `4B` variant:

1. Point Stage 1 to the pinned `4B` base snapshot (`ebb281ec70b05090aa6165b016eac8ec08e71b17`):
   ```bash
   torchrun --nproc_per_node=4 -m scripts.train_reader \
     --config configs/reader/warp.yaml \
     --out runs/reader_4b \
     --media-root data/media \
     --compiled-flow \
     weights=weights/Qwen3-VL-4B-Instruct
   ```
2. Point Stage 2 to the same `4B` base and Stage-1 `4B` adapter (`PredictorConfig.predictor_config` automatically sets `feature_dim = 2 * 1024 = 2048`, yielding `2,587,169` parameters):
   ```bash
   torchrun --nproc_per_node=4 -m scripts.train_predictor \
     --config configs/predictor/ranked_set.yaml \
     --out runs/predictor_4b \
     --media-root data/media \
     --compiled-flow \
     weights=weights/Qwen3-VL-4B-Instruct \
     vision_lora=runs/reader_4b/vision_lora_step0005188.pt
   ```

---

## 6. Troubleshooting

- **Multi-GPU NCCL hangs on PCIe / L40S servers (`NCCL_P2P_DISABLE=1`)**: On multi-GPU PCIe systems without NVLink/InfiniBand where platform ACS/IOMMU configuration breaks direct peer-to-peer DMA (observed on several NVIDIA L40S nodes), the first NCCL `all_reduce` can hang indefinitely. Export `NCCL_P2P_DISABLE=1` before launching `torchrun` or Slurm jobs so NCCL falls back to shared-memory transport; gradient synchronization for the LoRA (`~18M` params) or `GazePredictor` (`~2.7M` params) incurs negligible overhead.
- **Resuming interrupted runs (`--resume`)**: Both `train_reader.py` and `train_predictor.py` trap `SIGTERM` and `SIGUSR1`, complete the in-flight optimizer step, atomically write `last.pt` with per-rank RNG states (`CPU`, `CUDA`, `Python`, `NumPy`), and exit cleanly. Resume from the same run directory with the original manifests, hyperparameters and `WORLD_SIZE`. On a new machine you may change `--media-root` (or `OCULA_MEDIA_ROOT`); every other setting must match the original run.
- **Weights & Biases (`WANDB_*`)**: Install `pip install -e ".[wandb]"` and export `WANDB_API_KEY` (plus optional `WANDB_ENTITY` or `WANDB_MODE=offline`). W&B logging in `ocula/utils.py` is strictly fail-open: if `api.wandb.ai:443` does not respond within `5 s`, the run automatically switches to `WANDB_MODE=offline` (or logs `"wandb": "disabled"` on error) and continues training uninterrupted.
- **Smoke runs (`--stop-after N`)**: Pass `--stop-after 2` to either trainer to verify end-to-end data loading, gradient clipping, and checkpoint serialization in two steps before starting a full allocation.
