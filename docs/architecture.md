# Architecture

Ocula implements active sparse perception around Qwen3-VL (`8B` and `4B`): a boundary-preserving foveated warp resamples each frame pair around the current gaze point before encoding, a single visual-tower pass produces both gaze-prediction features and language-model visual tokens, and a lightweight recurrent network predicts the next gaze point independently of downstream questions.

---

## 1. One Observation and the Acquisition Loop

Each observation is a **native pair** $\mathbf{I}_t = (I_{t,1}, I_{t,2})$ of two consecutive sampled source frames read at a shared normalized gaze point $g_t \in [0, 1]^2$ and stamped with the second frame's presentation time (`ocula/data/pairs.py`). For each step $t$:

1. **Sensor & Foveated Warp (`ocula/models/geometry.py`)**
   `sensor_layout` forms a smooth radial sampling density $\rho_g(p)$ combining a uniform background with a Cauchy profile of radius $r = 0.10$ and warp strength $\alpha$ (`0.43` default), normalized to preserve unit mean and peak density when $g_t$ approaches image boundaries. On a grid with 192 cells along the longer side, Ocula solves $\Delta\phi = 1 - \rho_g$ under zero normal flux via a discrete cosine transform and integrates the boundary-preserving Moser-type density flow over 32 fourth-order Runge–Kutta steps so output patches carry equal sampling mass under the fixed budget (`16,384` nominal pixels $\approx 64$ ViT patches, or `16` LLM tokens after $2 \times 2$ merging). `planned_raster` / `general_raster` resamples both frames onto a regular rectangular grid using 8-tap Jacobian-footprint antialiasing over an image pyramid.

2. **Visual Tower & LoRA (`ocula/models/tower.py`, `ocula/models/lora.py`, `ocula/models/qwen3.py`)**
   Because the warped output remains a regular grid, `FoveatedTower` and `FoveatedEncoder` feed the resampled frame pair directly through Qwen3-VL's 3D temporal patch stem, 27 vision blocks on `8B` or 24 on `4B` (retaining Qwen's native grid positional embeddings), and DeepStack mergers. One forward pass yields:
   - **Predictor tap features $F_t$**: unmerged post-block hidden states from zero-indexed blocks `[14, 8]` concatenated along channels (`2,304` dimensions on `8B`, `2,048` on `4B`);
   - **Reader visual outputs $Z_t$**: merged main visual embeddings (post-block 26 on `8B`, 23 on `4B`) and three auxiliary DeepStack streams (blocks `[8, 16, 24]` on `8B`, `[5, 11, 17]` on `4B`).
   Stage-1 visual adaptation trains rank-32 LoRA (`lora_alpha = 64`, giving a scale of 2) on all vision blocks (27 on `8B`, 24 on `4B`) and merger projections; `load_vision_lora` merges the adapter weights for inference and evaluation.

3. **Recurrent Gaze Predictor & Acquisition Loop (`ocula/models/predictor.py`, `ocula/models/layers.py`, `ocula/rollout.py`)**
   `GazePredictor` ($P_\vartheta$, `2,719,265` parameters on `8B`, `2,587,169` on `4B`) updates a compact recurrent state `PredictorState` ($s_t$) and predicts $g_{t+1}$:
   - **Recurrent memory**: $2 \times 2$ spatially pooled tap features $\bar{F}_t$ are projected and augmented with Fourier source-position embeddings, log-extents, and gaze-relative displacements, then concatenated with a timing/action token $c_t$ and a decaying $8 \times 8$ fixation-visit token $h_t$ (`4.0 s` half-life) to form evidence $E_t$. Four memory slots $M_t$ update via self-attention, cross-attention to $E_t$, FFN, and a learned per-slot time-conditioned gate $\gamma_t$.
   - **Retinotopic readout**: each unmerged patch initializes a localization query from $F_t$, its source bounding box $B_{t,j}$, gaze-relative offset, and bilinearly sampled visit value, attending over $E_t$, $M_t$, and unmerged patch keys (`PredictorAttention`) with an extent-normalized Gaussian spatial window bias.
   - **Anchored decoding**: each patch outputs a cell routing logit $a_{t,j}$, a 2D logit-space offset $\delta_{t,j}$ added to the clipped box-relative logit anchor $b_{t,j}$ of $g_t$, and diagonal scales $\sigma_{t,j} \in [0.02, 4.0]$. Greedy decoding chooses $j^* = \arg\max_j a_{t,j}$ and $g_{t+1} = \ell_{t,j^*} + w_{t,j^*} \odot \operatorname{sigmoid}(b_{t,j^*} + \delta_{t,j^*})$ (an optional `RankedIOR` dwell breaker is also supported).
   `AcquisitionLoop` pairs `GazePredictor` with `FoveatedEncoder` in causal episodes of `episode_frames` observations (`16` default). At each episode start, `PredictorState` resets and the initial observation uses a centered warped view (`initial_read="centre_warp"`), while all visual outputs $\{Z_t\}_{t=1}^T$ accumulate into the clip's `VideoRepresentation` without access to any question.

4. **Cached Language Reader (`ocula/models/qwen3.py`, `ocula/pipeline.py`, `ocula/data/mcq.py`, `ocula/training/qa.py`)**
   `EmbeddedReader` maps each retained visual token into the frozen language model at its continuous source-image center (`layout.token_centres()`) using 4-row M-RoPE coordinates (`prefix()`). `_cached_prefix` runs a single prefill pass over the visual prefix (where visual embeddings and DeepStack streams are injected once) to populate a `DynamicCache`:
   - **Multiple-choice QA (`EmbeddedReader.answer`)**: evaluates candidate option letters in their official order via fp32 `lm_head` projection on the final suffix state and computes exact CPU `float64` log-probabilities (`option_logp_exact`).
   - **Open-ended generation (`EmbeddedReader.generate`)**: allocates an isolated `DynamicCache` per question and performs greedy decoding while separating logical M-RoPE coordinates (`prefix.next_position + offset`) from physical KV indices (`cache_position = arange(start, start + length)`), matching uncached full-sequence forwards step by step without invoking the ViT or `GazePredictor` again.

---

## 2. Package Layout & Dependency Layering

| Module / Package | Responsibility |
| --- | --- |
| `ocula/models/` | Cauchy density & Moser-type flow geometry and rasterization (`geometry.py`), `FoveatedTower` (`tower.py`), visual LoRA (`lora.py`), `FoveatedEncoder` & `EmbeddedReader` (`qwen3.py`), `GazePredictor` (`predictor.py`, `layers.py`), post-encoding token compression baselines (`compress.py`) |
| `ocula/data/` | Acquisition manifests & portable media resolution (`acquisition.py`), exact-PTS PyAV decoding (`source_clock.py`), Perception Test frame cutoffs (`source_cutoff.py`), native pairs (`pairs.py`), deterministic QA schedules (`qa_schedule.py`), domain-balanced samplers (`samplers.py`), gaze labels & teacher protocol validation (`labels.py`, `semantic_gaze.py`), MCQ formatting (`mcq.py`), Core8 protocol (`eval_protocol.py`) |
| `ocula/teacher/` | Zero-extra-dependency offline multimodal teacher labeling: strictly causal frame packets (`packet.py`), stdlib OpenAI-compatible HTTP client (`client.py`), and pure-Python schema validation, resumable per-video ledger & export (`export.py`) |
| `ocula/training/` | Stage-1 Visual LoRA Reader training & DEV selection (`reader.py`), Stage-2 `GazePredictor` training (`predictor.py`), ranked-candidate loss (`predictor_loss.py`), autonomous gaze DEV evaluation (`predictor_eval.py`), shared MCQ scoring (`qa.py`) |
| `ocula/runtime/` | Numba-compiled Moser flow (`flow.py`), device-side sensor planning (`sensor.py`), device-resident rollout views (`gaze.py`), `PredictorGraphRuntime` CUDA Graphs (`graph.py`), unified `FastInferenceRuntime` (`fast.py`) |
| `ocula/rollout.py` | `AcquisitionLoop`, `Step`, `Trajectory`, and `RankedIOR` |
| `ocula/pipeline.py` | High-level `OculaPipeline.from_pretrained(...)`, `observe()`, and `ask()` (MCQ & open-ended) |
| `ocula/visualize.py` | Zero-extra-dependency three-panel comparison renderer (`MP4` via PyAV, adaptive `GIF` via Pillow) |
| `ocula/{config,utils}.py` | Strict dataclass YAML/CLI configuration, deterministic seed streams, atomic writes, `torchrun` / Slurm initialization, and fail-open W&B logging |
| `scripts/` | CLI entry points (`demo.py`, `evaluate.py`, `export_gaze.py`, `label_teacher.py`, `profile_efficiency.py`, `train_reader.py`, `train_predictor.py`), dataset builders (`scripts/data/`), and audit/reporting tools (`scripts/tools/`) |

 Layering invariants are strictly unidirectional: `ocula/data` and `ocula/models` do not import each other; `ocula/training` never imports `ocula/runtime`; and `ocula` never imports `scripts`.

---

## 3. Training & Portable Execution

Training proceeds in two sequential stages with the language model frozen throughout (see [`training.md`](training.md)):

- **Stage 1 — Visual Encoder Adaptation (`ocula/training/reader.py`)**: `CompleteQASchedule` (`ocula/data/qa_schedule.py`) deterministically schedules two complete passes over the QA corpus, visiting each question group once at $\alpha = 0.43$ and once at $\alpha = 0.60$. Questions belonging to the same video share one visual forward pass; cross-entropy gradients accumulate on detached visual tokens before backpropagating through the visual tower in a single pass. Rank-level determinism is enforced (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, one intra-op CPU thread per rank, and identical LoRA matrix initialization before distributed steps).
- **Stage 2 — Recurrent Gaze Predictor (`ocula/training/predictor.py`)**: trains `GazePredictor` from random initialization on top of the frozen adapted tower (`reader_outputs=False`). Each visit decodes a window of 16 native pairs (`ocula/data/pairs.py`), and `ocula/training/predictor_loss.py` fits cell routing cross-entropy and within-box logit-Gaussian mixture density against 1–3 offline ranked teacher candidates ([`../configs/teacher/README.md`](../configs/teacher/README.md)) along the student's rollout, linearly decaying teacher-forcing probability from `0.5` to `0.0`. `PredictorConfig.predictor_config` derives `feature_dim` automatically from `vision_hidden_dim * len(tap_blocks)`.

`ocula.utils.init_distributed` reads standard `torchrun` (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`) or Slurm (`SLURM_PROCID`, `SLURM_NTASKS`, `SLURM_LOCALID`) variables. `OCULA_DIST_BACKEND=gloo` with `OCULA_RANKS_PER_GPU` allows several CUDA ranks to share a GPU in Gloo tests, and `scripts/evaluate.py` supports single-process CPU execution (`--runtime reference`) when CUDA is unavailable. On PCIe-only multi-GPU systems where platform ACS/IOMMU settings break direct peer-to-peer DMA, export `NCCL_P2P_DISABLE=1` before multi-GPU `nccl` runs.

---

## 4. Contract & Reproducibility Guards

- **Checkpoints & Base Identity (`ocula/training/predictor.py`, `ocula/pipeline.py`)**: Predictor checkpoints use `CHECKPOINT_KIND = "ocula_predictor_v1"`. Their contract records `GazePredictorConfig`, `SensorConfig`, `tap_blocks`, `initial_read`, `nominal_dt`, the base model's multi-file `weights_identity`, and the `vision_lora_id` digest of the merged adapter. `load_checkpoint` and `loop_from_checkpoint` require a byte-identical sorted-JSON contract and validate all 83 state tensor keys, shapes, dtypes, and layouts before `load_state_dict(..., strict=True)`; the training and evaluation scripts compute `weights_identity` from the base snapshot they load. `OculaPipeline.from_pretrained` instead trusts the Hugging Face cache and never re-hashes the base: it loads an official release or any local directory with `vision_lora.pt` and `predictor.pt`, checks the two files' records against each other (the predictor's `vision_lora_id` and the adapter's base identity), and, before loading any weights, checks that the base's vision tower gives the predictor's input width (`len(tap_blocks) × vision_config.hidden_size = feature_dim`: `2304` for `8B`, `2048` for `4B`). Evaluating a trained predictor at a different $\alpha$ requires explicit `--allow-sensor-transfer` and records the override in the output report.
- **Evaluation & Source Cutoffs (`ocula/data/eval_protocol.py`, `ocula/data/source_cutoff.py`, `scripts/tools/core8_report.py`)**: `eval_protocol.py` enforces fixed benchmark denominators (any failed video scores zero rather than dropping questions). `source_cutoff.py` resolves Perception Test's declared `decoded_frame_cut_v1` (`[0, stop_exclusive)`) directly against exact PyAV decoded presentation timestamps (`source_clock.py`), never packet ordinals or nominal FPS. `core8_report.py` audits complete reports against [`../configs/eval/core8.yaml`](../configs/eval/core8.yaml), recomputes argmax predictions from `option_logp_exact`, and records path-independent `manifest_content_sha256` digests.
- **Data & Configuration Hygiene (`scripts/data/`, `ocula/config.py`)**: `scripts/data/build_predictor_split.py` removes any training video connected to Core8 benchmarks through transitive closure over both `parent` IDs and resolved media files, and verifies ranked candidate invariants. `load_config` rejects unknown YAML or CLI override keys immediately, and `train_reader` checks `check_warp` for fold-free Jacobians before loading weights.

---

## 5. The `fast` Inference Runtime

`scripts.evaluate` and `scripts.demo` accept `--runtime {auto,fast,reference}`; the Python pipeline takes the `runtime` keyword. The efficiency profiler reads the runtime from the selected YAML panel. On CUDA, `auto` selects `fast` for an active learned predictor. The evaluator also accepts `--compiled-flow`, which pins `auto` to `reference` with compiled host flow.

`FastInferenceRuntime` (`ocula/runtime/fast.py`) leaves the Qwen3-VL vision tower, merged LoRA weights, `EmbeddedReader`, and scoring math untouched—preserving bit-exact parity with `reference`—while optimizing three gaze-specific execution paths:

1. **Compiled Moser Flow (`ocula/runtime/flow.py`, `optimized_flow`)**: compiles the point-wise density normalization, finite-difference gradients, bilinear velocity interpolation, and 32-step RK4 loop around the DCT Poisson solve with Numba, cross-checking its output against the NumPy reference on first invocation.
2. **Device Sensor Planning (`ocula/runtime/sensor.py`, `SensorInferenceRuntime`)**: constructs the 8-tap antialiasing grid directly on the target CUDA device and compiles footprint Jacobian arithmetic for all foveated reads (learned policies and controls alike), paired with bounded LRU layout memoization (`memoize_geometry`).
3. **Device-Resident Loop & Predictor CUDA Graphs (`ocula/runtime/gaze.py`, `ocula/runtime/graph.py`)**: `InferenceEncoder` retains tap tensors on CUDA across rollout steps instead of copying intermediate features to host memory, `InferencePredictor` executes greedy cell/coordinate selection with a single scalar host transfer and CPU visit-index update, and `PredictorGraphRuntime` captures and replays persistent CUDA Graphs of `GazePredictor`'s forward pass keyed by tensor shapes, strides, and dtypes. Normalized `patch_boxes` and inverse source dimensions are copied into static graph input buffers before each replay, allowing one captured graph to serve arbitrary source aspect ratios that share the same patch count.

---

## 6. Development & Tests

The tests run offline on the CPU: `tests/conftest.py` builds a randomly initialized tiny Qwen3-VL around the real `Qwen3-VL-8B-Instruct` processor files, so no model weights are needed. Fetch those files once, then run the lint and test commands of [CI](../.github/workflows/ci.yml):

```bash
pip install -e ".[dev,data]"
hf download Qwen/Qwen3-VL-8B-Instruct \
  config.json generation_config.json chat_template.json preprocessor_config.json \
  video_preprocessor_config.json tokenizer_config.json tokenizer.json merges.txt vocab.json \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir weights/Qwen3-VL-8B-Instruct

ruff check . && ruff format --check .
pytest
```

`weights/Qwen3-VL-8B-Instruct` is the default processor location; set `OCULA_LOCAL_PROCESSOR` to use another directory. Without these files the tests that need the tiny model are skipped (in CI, or with the variable set, they fail instead). `tests/test_recipe_golden.py` pins the Reader and Predictor training recipes and the evaluator's reads to recorded values (`tests/data/recipe_golden.json`): a failure there means a numerical recipe changed.

---

## 7. Glossary: Paper Terms and Code Names

| Paper term | Code name | Where |
| --- | --- | --- |
| Observation $I_t$, a pair of consecutive frames | native pair; `Observation` (one pair read at one gaze) | `ocula/data/pairs.py`, `ocula/models/qwen3.py` |
| Gaze point $g_t$ | `fixation`, normalized $(x, y)$ with $(0.5, 0.5)$ at the center | `ocula/rollout.py` (`Step`), `ocula/pipeline.py` (`StepFixation`) |
| Warp $\mathcal{W}$, warp strength $\alpha$, patch budget | sensor: `SensorConfig` (`alpha`, `radius`, `pixels`), `sensor_layout` | `ocula/models/geometry.py` |
| Visual encoder (LoRA-adapted Qwen3-VL ViT) | `FoveatedTower`, `FoveatedEncoder`; adapter file `vision_lora.pt` | `ocula/models/tower.py`, `ocula/models/qwen3.py`, `ocula/models/lora.py` |
| Gaze predictor $P_\vartheta$ and its state $s_t$ | `GazePredictor`, `PredictorState`; checkpoint `predictor.pt` | `ocula/models/predictor.py` |
| Frozen language model answering from $\mathcal{V}_T$ | Reader: `EmbeddedReader` | `ocula/models/qwen3.py` |
| Video representation $\mathcal{V}_T$ | `VideoRepresentation` | `ocula/pipeline.py` |
| Episodes, each starting from a reset state and a centered gaze point | `AcquisitionLoop`; `episode_frames`, `initial_read="centre_warp"` | `ocula/rollout.py` |
| Stage 1: visual encoder training | Reader training | `ocula/training/reader.py`, `scripts/train_reader.py`, `configs/reader/` |
| Stage 2: gaze predictor training | Predictor training | `ocula/training/predictor.py`, `scripts/train_predictor.py`, `configs/predictor/` |
| Offline teacher and its ranked gaze targets | teacher labels; ranked candidates (1–3 per decision) | `ocula/teacher/`, `scripts/label_teacher.py`, `ocula/training/predictor_loss.py` |
| Center / Random | `--predictor centre=centre` / `--predictor random=seededrandom:47` | `scripts/evaluate.py` |
| Uniform / Dense Uniform | the read `pair:0.3s@256:16384` / `pair:0.3s@256:16384#x2` on the pretrained weights | `scripts/evaluate.py` |
| One evaluated input setting (frames, budget, gaze source) | read: `pair:FRAMES:PIXELS[:sSIDE][\|READ][#COMP]` | [reproduction.md §3](reproduction.md#3-read-specification--runtime-selection) |
| The eight video QA benchmarks | Core8 | `configs/eval/core8.yaml`, `ocula/data/eval_protocol.py` |
| (code only) | label set: fixations per source frame, written by `scripts/export_gaze.py` and replayed with `--label-set` | `ocula/data/labels.py` |
| (code only) | placement ledger: stored fixations at which Stage-1 training reads its frames | [training.md §2.1](training.md#21-stage-1-reader-manifest--centre-warp-placement-ledgers) |
| (code only) | `fast` / `reference` runtime: bit-identical executions of the same model (§5) | `ocula/runtime/` |
