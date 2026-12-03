# Reproducing Paper Results

These commands reproduce the Qwen3-VL rows of the 8B accuracy and gaze-placement comparisons (Tables 1–2, 39,141 questions) and the shared-profiler measurements of visual compute and latency (Table 3). [Paper, Appendix B](https://arxiv.org/html/2612.02359v1#A2)

---

## 1. Checkpoints & Directory Setup

Download the pinned upstream `Qwen/Qwen3-VL-8B-Instruct` snapshot (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) and the `Ocula-ASP/Ocula-Qwen3-VL-8B` checkpoints (`vision_lora.pt` and `predictor.pt`):

```bash
hf download Qwen/Qwen3-VL-8B-Instruct \
  chat_template.json config.json generation_config.json merges.txt model.safetensors.index.json \
  preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json \
  model-0000{1,2,3,4}-of-00004.safetensors \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir weights/Qwen3-VL-8B-Instruct

hf download Ocula-ASP/Ocula-Qwen3-VL-8B vision_lora.pt predictor.pt \
  --local-dir weights/ocula-8b
```

The official pipeline verifies both published artifact digests and the 14-file base identity. The lower-level evaluation and training tools also accept locally trained checkpoints. For the published 8B files, check the release hashes before running these tools:

```bash
(cd weights/ocula-8b && sha256sum -c - <<'SHA'
9d19e057f13573a8a897e71254bae9744772606f673ed3bf1be64bec1ddcd3b2  vision_lora.pt
32e26c19ac5762f83cd24e1633eb7939a62c58f857eee1186750d003d6169c25  predictor.pt
SHA
)
```

---

## 2. Core8 Benchmark Suite & Manifest Construction

[`configs/eval/core8.yaml`](../configs/eval/core8.yaml) defines the frozen **Core8** evaluation roster in the column order of Tables 1 and 2:

| Dataset Key (`core8.yaml`) | `--bench` (`build_manifest.py`) | Manifest File | Clips | Source Parents | Questions | Evaluation Scope |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `hrvideobench` | `hrvideobench` | `hrvideobench.jsonl` | 200 | 200 | 200 | Full benchmark |
| `mme_videoocr` | `mme_videoocr` | `mme_videoocr.jsonl` | 1,121 | 1,121 | 1,456 | Multiple-choice subset (`1,456 / 2,000`) |
| `perception_valid_full` | `perception_valid` | `perception_valid_full.jsonl` | 5,260 | 5,260 | 19,140 | Validation MC split (`362` clips end at official cut) |
| `tomato` | `tomato` | `tomato.jsonl` | 1,397 | 690 | 1,484 | Full benchmark (YouTube ID, direct media URL, or demonstration recording as parent) |
| `motionbench` | `motionbench` | `motionbench.jsonl` | 2,705 | 2,520 | 4,017 | Public dev split (local multi-option MCQs) |
| `tempcompass` | `tempcompass` | `tempcompass.jsonl` | 410 | 315 | 1,580 | Multi-choice task (forward/reverse clips share source parent) |
| `nextqa_test_full` | `nextqa_test` | `nextqa_test_full.jsonl` | 1,000 | 1,000 | 8,564 | Test split |
| `videomme_full` | `videomme` | `videomme_full.jsonl` | 900 | 900 | 2,700 | Full v1 benchmark, frames only (no subtitles or audio) |
| **Total** | | | **12,993** | **12,006** | **39,141** | |

### Building Local JSONL Manifests

Install the Parquet dependencies with `pip install -e ".[data]"`. Place each benchmark under `datasets/` using the annotation and media layout read by the [manifest builders](../scripts/data/build_manifest.py). For TOMATO and MotionBench, `--root` points to the directory containing the benchmark folder. For the other six, it points to the benchmark folder itself.

For NExT-QA, extract the official videos under `datasets/NExT-QA/media/NExTVideo/` and the test annotations to `datasets/NExT-QA/annotations/test.csv`. Build a local ID-to-path index once:

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("datasets/NExT-QA")
videos = sorted((root / "media/NExTVideo").rglob("*.mp4"))
if not videos or len({p.stem for p in videos}) != len(videos):
    raise ValueError("NExT-QA needs one extracted MP4 per source video ID")
(root / "video_index.jsonl").write_text("".join(
    json.dumps({"id": p.stem, "path": str(p.resolve())}) + "\n" for p in videos
))
PY
```

Generate all eight manifests from the repository root:

```bash
python -m scripts.data.build_manifest --bench hrvideobench     --out data/core8/manifests/hrvideobench.jsonl
python -m scripts.data.build_manifest --bench mme_videoocr     --out data/core8/manifests/mme_videoocr.jsonl
python -m scripts.data.build_manifest --bench perception_valid --out data/core8/manifests/perception_valid_full.jsonl
python -m scripts.data.build_manifest --bench tomato           --out data/core8/manifests/tomato.jsonl
python -m scripts.data.build_manifest --bench motionbench      --out data/core8/manifests/motionbench.jsonl
python -m scripts.data.build_manifest --bench tempcompass      --out data/core8/manifests/tempcompass.jsonl
python -m scripts.data.build_manifest --bench nextqa_test      --out data/core8/manifests/nextqa_test_full.jsonl
python -m scripts.data.build_manifest --bench videomme         --out data/core8/manifests/videomme_full.jsonl
```

### Protocol Notes

- **Perception Test frame cutoff (`ocula/data/source_cutoff.py`)**: The builder requires the official `valid/cut_frame_mapping_valid.json` under the Perception Test root. The published split uses SHA-256 `3cd9ae2d56f28ba70fa80ccca04aca6481ebab1bf1099f3aabe92afad89a67f7`. It defines 362 finite cuts and 4,898 uncut clips in the validation roster. Every `perception_test` entry in `perception_valid_full.jsonl` must declare an explicit `frame_cut` dictionary (`schema: "decoded_frame_cut_v1"`, `index_basis: "decoded_presentation_order_zero_based"`, `convention: "declared_protocol_stop_exclusive"`, `video_id`, `mapping_sha256`, and `stop_exclusive`: the positive integer stop index for the 362 clipped validation videos, or `-1` where no cut applies). `scripts/evaluate.py` resolves `[0, stop_exclusive)` directly on decoded PyAV presentation timestamps (`ocula/data/source_clock.py`) and supports `zip:ARCHIVE::MEMBER` media paths out of the box.
- **Fixed denominators & option order**: Candidate options retain their official benchmark order (`rotation = 0`). Predictions take the argmax over restricted next-letter fp32 logits, and `option_logp_exact` stores their float64 log-softmax. Every manifest question counts in the denominator (failed clips score zero and write `.incomplete.json`, which `core8_report.py` refuses).
- **Domain overlap**: Stage 1 uses the training splits of Perception Test and NExT-QA. Stage 2 also uses separate MotionBench caption-training videos. Evaluation source-video IDs are disjoint from both training stages.

---

## 3. Read Specification & Runtime Selection

`scripts/evaluate.py` evaluates one or more reads of the form `pair:FRAMES:PIXELS[:sSIDE][|READ][#COMP]`:

- **Main protocol (`pair:0.3s@256:16384`)**: samples the latest available frame at each `0.3 s` tick up to `256` frames (thinning longer sequences uniformly across the clip) and groups consecutive frames into up to `128` native pairs (`0.6 s` nominal pair spacing), each budgeted at `16,384` nominal pixels (`64` ViT patches / `16` LLM tokens).
- **Token compression suffixes (`#x2` and `#x2.<method>`)**: encode a uniform grid `2×` denser per side (`256` patches / `64` tokens per pair), then either keep all tokens (`#x2`, *Dense Uniform*) or compress post-merger tokens to `1×` (`#x2.pool2`, `#x2.medoid2`, `#x2.rand25`, `#x2.evs25`, `#x2.divprune25`; `ocula/models/compress.py`).
- **Foveated reads (`|NAME:ALPHA[:RADIUS]`)**: warp each pair at the required strength `ALPHA` (use `0.43` for the paper). The optional `RADIUS` defaults to `0.1`. Fixations come from `--predictor NAME=SPEC` or `--label-set NAME=PATH`, segmented into episodes of `--episode-frames 16` starting with `--initial-read centre_warp`.
- **Execution runtime (`--runtime {auto,fast,reference}`)**: `auto` (default) selects `fast` on CUDA whenever at least one selected read uses a learned predictor (replaying `PredictorGraphRuntime` CUDA Graphs and compiled host sensor flow with bit-exact parity to `reference`), and `reference` otherwise. Passing `--compiled-flow` pins `auto` to `reference` with Numba-compiled Moser flow (`optimized_flow`) and cannot be combined with explicit `--runtime fast`.

Multi-GPU data-parallel evaluation is supported via `torchrun --nproc_per_node=N -m scripts.evaluate ...` (if running multi-GPU `nccl` on PCIe-only nodes without P2P DMA, set `export NCCL_P2P_DISABLE=1`). Report filenames replace `:` with `_`, `@` with `_at_`, and `|` or `#` with `__` (e.g., `pair_0.3s_at_256_16384__ocula_0.43.json`).

---

## 4. Reproducing Tables 1 and 2 (Core8 Video QA)

The Qwen3-VL runs use **Group A** (frozen pretrained `Qwen3-VL-8B-Instruct` for Dense Uniform, post-encoding token compression baselines, and sparse Uniform) and **Group B** (adapted Visual LoRA Reader shared by Center, Random, and Ocula).

### Group A: Pretrained Frozen Qwen3-VL-8B Baselines

```bash
BENCHMARKS=(
  hrvideobench mme_videoocr perception_valid_full tomato
  motionbench tempcompass nextqa_test_full videomme_full
)

for DATASET in "${BENCHMARKS[@]}"; do
  python -m scripts.evaluate \
    --weights weights/Qwen3-VL-8B-Instruct \
    --initial-read centre_warp \
    --episode-frames 16 \
    --runtime auto \
    --manifest "data/core8/manifests/${DATASET}.jsonl" \
    --out "runs/core8_frozen/${DATASET}" \
    --reads pair:0.3s@256:16384 \
            "pair:0.3s@256:16384#x2" \
            "pair:0.3s@256:16384#x2.pool2" \
            "pair:0.3s@256:16384#x2.medoid2" \
            "pair:0.3s@256:16384#x2.rand25" \
            "pair:0.3s@256:16384#x2.evs25" \
            "pair:0.3s@256:16384#x2.divprune25"
done
```

### Group B: Adapted Visual LoRA Reader (Center, Random, and Ocula)

```bash
for DATASET in "${BENCHMARKS[@]}"; do
  python -m scripts.evaluate \
    --runtime auto \
    --weights weights/Qwen3-VL-8B-Instruct \
    --vision-lora weights/ocula-8b/vision_lora.pt \
    --initial-read centre_warp \
    --episode-frames 16 \
    --manifest "data/core8/manifests/${DATASET}.jsonl" \
    --out "runs/core8_ocula/${DATASET}" \
    --predictor centre=centre \
    --predictor random=seededrandom:47 \
    --predictor ocula=weights/ocula-8b/predictor.pt \
    --reads "pair:0.3s@256:16384|centre:0.43" \
            "pair:0.3s@256:16384|random:0.43" \
            "pair:0.3s@256:16384|ocula:0.43"
done
```

Table 1 also includes V-CAST (the released Qwen3 selector), AutoGaze (NVILA-8B-HD-Video), and OneVision (LLaVA-OneVision-2-8B-Instruct). Reproducing those rows requires their separate implementations. AutoGaze and OneVision use an Ocula-matched per-clip visual-token cap, with adaptive grouping for the main OneVision result. See the paper’s [token pruning](https://arxiv.org/html/2612.02359v1#A2.SS3) and [patch-selection](https://arxiv.org/html/2612.02359v1#A2.SS4) protocols.

### Auditing Reports & Computing Paired Bootstrap Intervals

Use `scripts/tools/core8_report.py` to verify report completeness, recompute every answer from `option_logp_exact` against the Core8 manifests, and compute source-parent clustered paired bootstrap intervals (`--preset paper-main`: clusters by `parent` within each benchmark, **4,000** paired draws, `seed = 47`, equal benchmark weight in macro, two-sided unrounded 95% percentile intervals `significant_95`):

```bash
# 1. Audit and collect 0/1 correctness vectors across all 8 benchmarks (39,141 questions)
python -m scripts.tools.core8_report collect \
  --host local \
  --manifests data/core8/manifests \
  --out runs/core8_bits.json \
  --arm "uniform=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384.json" \
  --arm "dense=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.json" \
  --arm "pool2=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.pool2.json" \
  --arm "medoid2=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.medoid2.json" \
  --arm "rand25=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.rand25.json" \
  --arm "evs25=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.evs25.json" \
  --arm "divprune25=runs/core8_frozen/{dataset}/pair_0.3s_at_256_16384__x2.divprune25.json" \
  --arm "centre=runs/core8_ocula/{dataset}/pair_0.3s_at_256_16384__centre_0.43.json" \
  --arm "random=runs/core8_ocula/{dataset}/pair_0.3s_at_256_16384__random_0.43.json" \
  --arm "ocula=runs/core8_ocula/{dataset}/pair_0.3s_at_256_16384__ocula_0.43.json"

# 2. Compare accuracies (first arm minus second, in percentage points) and compute 95% CIs
python -m scripts.tools.core8_report compare runs/core8_bits.json \
  --arms ocula uniform --preset paper-main

python -m scripts.tools.core8_report compare runs/core8_bits.json \
  --arms ocula centre --preset paper-main

python -m scripts.tools.core8_report compare runs/core8_bits.json \
  --arms ocula random --preset paper-main
```

Because subtle kernel differences across GPU architectures can flip borderline bf16 ties, `compare` refuses arms recorded under different `--host` tags unless `--allow-cross-host` is explicitly passed. To verify report-by-report bit-exactness across two runs on the same host (`--atol 0` default):

```bash
python -m scripts.tools.core8_report diff \
  runs/core8_ocula_ref/hrvideobench runs/core8_ocula/hrvideobench --atol 0
```

---

## 5. Reproducing Paper Table 3 (Streaming Compute & Latency)

[`configs/eval/efficiency.yaml`](../configs/eval/efficiency.yaml) defines the single-GPU streaming efficiency protocol over a stratified 96-question sample (`12` distinct videos per Core8 benchmark, `batch = 1`, `bf16`, PyTorch SDPA, excluding video decoding). Each panel runs `2` untimed warmup questions, then profiles each of the `96` questions once under `FlopCounterMode` and `3` timed rounds with read order rotated per question and round.

Rebuild the frozen 96-question roster against the eight manifests created above. Run this block from the repository root. The roster digest covers the ordered benchmark, video, record index and question UID for all 96 entries. The sample file and its manifest digests also record the local media paths, so the block writes a matching local profiler config.

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

manifests = Path("data/core8/manifests")
sample = Path("data/efficiency/sample_v1.json")
sets = ["hrvideobench", "tempcompass", "videomme_full", "tomato", "mme_videoocr",
        "motionbench", "nextqa_test_full", "perception_valid_full"]
queries, digests = [], {}
for index, name in enumerate(sets):
    raw = (manifests / f"{name}.jsonl").read_bytes()
    digests[name] = hashlib.sha256(raw).hexdigest()
    videos = sorted(map(json.loads, raw.splitlines()), key=lambda v: v["video_id"])
    rng = np.random.default_rng([20261029, index])
    for i in sorted(rng.choice(len(videos), size=12, replace=False)):
        v = videos[i]
        slots = [j for j, q in enumerate(v["records"]) if q.get("task_type", "mcq") == "mcq"]
        j = slots[int(rng.integers(len(slots)))]
        queries.append(dict(set=name, video_id=v["video_id"], record=j,
                            uid=v["records"][j]["question_uid"]))
identity = json.dumps(queries, sort_keys=True, separators=(",", ":")).encode()
if hashlib.sha256(identity).hexdigest() != "537f623dca47713039108607543837314d9b148366b9446eb0582f29007a278d":
    raise ValueError("Core8 inputs produced a different efficiency roster")
sample.parent.mkdir(parents=True, exist_ok=True)
sample.write_text(json.dumps(dict(version="efficiency_sample_v1", seed=20261029,
    per_set=12, sets=sets, manifests_dir=str(manifests.resolve()),
    manifest_sha256=digests, queries=queries), indent=1))
config = yaml.safe_load(Path("configs/eval/efficiency.yaml").read_text())
config.update(sample=str(sample), sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest())
(sample.parent / "efficiency.local.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
```

Run both panels sequentially on **one dedicated GPU** so each panel's reads share identical clock/thermal conditions against its in-panel `Uniform` anchor (`pair:0.3s@256:16384`):

```bash
# Panel 1: Frozen Qwen3-VL-8B (Uniform, Dense Uniform, and 5 token-compression baselines)
python -m scripts.profile_efficiency \
  --config data/efficiency/efficiency.local.yaml \
  --panel frozen \
  --weights weights/Qwen3-VL-8B-Instruct \
  --sample data/efficiency/sample_v1.json \
  --out runs/efficiency/frozen

# Panel 2: Adapted Reader on the fast runtime (Uniform anchor, Ocula, and Random gaze)
python -m scripts.profile_efficiency \
  --config data/efficiency/efficiency.local.yaml \
  --panel gaze \
  --weights weights/Qwen3-VL-8B-Instruct \
  --sample data/efficiency/sample_v1.json \
  --vision-lora weights/ocula-8b/vision_lora.pt \
  --predictor ocula=weights/ocula-8b/predictor.pt \
  --out runs/efficiency/gaze

# Summarize per-stage means, set-stratified 95% CIs, and ratios to each panel's Uniform anchor
python -m scripts.tools.efficiency_report \
  runs/efficiency/frozen runs/efficiency/gaze \
  --config data/efficiency/efficiency.local.yaml \
  --out runs/efficiency/summary.json
```

*(For a quick smoke check before a full 96-question run, pass `--per-set 1 --warmup 1 --rounds 1` to `scripts.profile_efficiency`.)*

### Hardware Reference: RTX 4090 vs. NVIDIA L40S

- **Paper Table 3 (`NVIDIA RTX 4090`)**: absolute numbers in the paper (`55.5` vs. `226.7 GFLOPs` [`-75.5%`]; Vision `17.9 ms` vs. Uniform `13.7 ms` [`1.30×`]; Selector `0.9 ms`, total acquisition `18.8 ms`; Answer `141 ms` vs. `142 ms`) were measured on one dedicated RTX 4090. Table 3 reports cost ratios to Ocula. Random gaze is an additional profiler control, outside that table.
- **Cross-GPU reproducibility (`NVIDIA L40S`)**: both panels include sparse `Uniform` as an internal anchor (cancelling the small per-layer wrapper overhead of merged PEFT modules in the `gaze` panel). Across three independent RTX 4090 runs, acquisition-latency ratios to Uniform varied by at most 1.4%. The L40S ratios differed from the main RTX 4090 run by at most 3.5%. [Measurement protocol](https://arxiv.org/html/2612.02359v1#A2.SS5)

---

## 6. Exporting Gaze Trajectories & Diagnostic Controls

### Question-Independent Trajectory Export & Replay

`scripts/export_gaze.py` runs `AcquisitionLoop` over a manifest without questions (`reader_outputs = False`) and writes a JSONL `--label-set` file (`--chunk` must match the Predictor's `episode_frames`, `16` for Ocula):

```bash
python -m scripts.export_gaze \
  --weights weights/Qwen3-VL-8B-Instruct \
  --vision-lora weights/ocula-8b/vision_lora.pt \
  --checkpoint weights/ocula-8b/predictor.pt \
  --manifest data/core8/manifests/hrvideobench.jsonl \
  --frames 0.3s@256 \
  --chunk 16 \
  --out runs/exports/hrvideobench_ocula.jsonl

# Replay exported fixations or evaluate online sensor-strength transfer (e.g., alpha=0.60)
python -m scripts.evaluate \
  --weights weights/Qwen3-VL-8B-Instruct \
  --vision-lora weights/ocula-8b/vision_lora.pt \
  --initial-read centre_warp \
  --episode-frames 16 \
  --allow-sensor-transfer \
  --manifest data/core8/manifests/hrvideobench.jsonl \
  --out runs/ablation/hrvideobench \
  --label-set replay=runs/exports/hrvideobench_ocula.jsonl \
  --predictor ocula=weights/ocula-8b/predictor.pt \
  --reads "pair:0.3s@256:16384|replay:0.43" \
          "pair:0.3s@256:16384|ocula:0.60"
```

### Placement Proposal & Control Transforms

For historical or ablation exports saved with `uniform` episode starts (`initial_read="uniform"`), two deterministic utilities derive controlled `--label-set` files on the exact exported frame roster:

```bash
# Convert a uniform-reset export into a centre-warp reset replay ledger
python -m scripts.data.derive_eval_placements \
  --source runs/exports/uniform_reset_export.jsonl \
  --chunk 16 \
  --out runs/exports/centre_reset_proposals.jsonl

# Build centre, benchmark-mean static, cross-video shuffle, or seeded random controls
python -m scripts.data.control_placements \
  --placements runs/exports/uniform_reset_export.jsonl \
  --mode shuffle \
  --seed 47 \
  --out runs/exports/shuffle_control.jsonl
```
