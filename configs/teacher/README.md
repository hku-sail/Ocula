# Offline Gaze Teacher Protocol

This directory defines the question-independent offline teacher annotation protocol
used to generate ranked gaze supervision for Stage-2 Gaze Predictor training
(see [Appendix A.3, Teacher annotations and ranked supervision](https://arxiv.org/html/2612.02359v1#A1.SS3)).

## Files

- `prompt.txt`: System prompt instructing the multimodal teacher to select a
  compact shared pool of 1–3 evidence-bearing anchors at the next planned target
  frame, ranked separately for single-frame and held-fixation pair acquisition.
- `schema.json`: Strict JSON Schema enforced on every usable teacher response
  (`candidates` and `pair_candidates`, `additionalProperties: false`).
- `request.example.json`: Example causal metadata payload (`protocol:
  "ocula_ranked_gaze"`) pairing 1–3 chronological full-source history frames at
  or before `current_time_seconds` with one uniform-budget coarse reference
  (`16,384` nominal pixels) of the latest history frame. No future frames,
  questions, or student scanpaths are supplied.
- `response.example.json`: Example valid response illustrating a shared pool
  ordered by single-frame priority (`candidates`) and zero-based references
  ordered by pair priority (`pair_candidates`, or `null` for `single_only`).

## Contract Summary

- Coordinates `(x, y)` are finite numbers in `[0, 1]` over the full source frame
  (top-left `(0, 0)`, bottom-right `(1, 1)`), anchored at `target_time_seconds`.
- For `single_and_pair`, the pair ranking contains one or more distinct indices
  into the shared pool. For `single_only`, `pair_candidates` is required to be
  `null`. Validate this against the request's acquisition mode.
- `importance` is an ordinal priority in `{1, 2, 3}` ordered non-increasingly in
  both `candidates` and `pair_candidates`.
- `changing` is `"yes"`, `"no"`, or `"unknown"` for observed temporal evolution
  within the supplied source history.
- Nearby anchors may represent distinct evidence in the same sampling cell. The loss merges exact duplicate coordinates and sums the weights of alternatives assigned to a cell.
- `confidence` in `[0, 1]` is localization audit metadata only, never a loss
  weight or gate.

## Running Offline Teacher Labeling (`scripts/label_teacher.py`)

The Stage-2 labels released in `Ocula-Train` were produced with GPT-6.1-Sol as
the offline teacher ([paper, Appendix A.3](https://arxiv.org/html/2612.02359v1#A1.SS3)).
The commands below run the same protocol against any OpenAI-compatible endpoint.

Ocula includes a zero-extra-dependency offline labeling pipeline (`ocula/teacher/`
+ `scripts/label_teacher.py`) using Python's standard library (`urllib.request`,
`ssl`, `concurrent.futures`) and pure-Python schema validation. It works with
any OpenAI-compatible multimodal `/v1/chat/completions` endpoint, including
local vLLM / SGLang servers (`Qwen/Qwen3-VL-32B-Instruct` or `72B`), OpenAI, or
Gemini's OpenAI-compatible API:

```bash
# Local vLLM / SGLang server (e.g., Qwen3-VL-32B-Instruct)
python -m scripts.label_teacher \
  --manifest data/raw/predictor_manifest.json \
  --media-root data/media \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-VL-32B-Instruct \
  --response-format json_schema \
  --concurrency 8 \
  --resume \
  --out runs/teacher_labels
```

- **Strict causal packets (`ocula/teacher/packet.py`)**: for each native-pair
  target slot (`2k + 2`, current observation at `2k + 1`), reads only up to 3
  historical frames with `pts <= current_time_seconds` (explicitly asserting zero
  future-frame access), scales history frames to long side `<= 768 px`, and
  renders the `16,384`-pixel uniform coarse reference of the latest history frame.
- **Structured responses.** In `json_schema` mode the HTTP response carries a single `result` object containing either the published candidate schema or an explicit unusable status and reason. The client unwraps it before validating and projecting candidates.
- **Recovery.** Each request batch saves accepted and explicitly quarantined decisions
  to an atomic per-video ledger. A transport failure stops the run. After restoring
  the endpoint, use `--resume` to request the outstanding decisions. Reuse requires
  the same entry, mode, prompt, schema, model, service host and route, generation settings, and image
  settings. Ledgers predating these identity checks are collected again once.
  Inspect the ledger when every response for a video was quarantined.
- **Projection.** The default `--mode pair` exports first-slot labels for native
  pairs and their held-fixation ranking. Use `--mode single` to collect
  single-frame rankings on the full decision clock after warmup.
- **Pre-labeled official training annotations**: sanitized labels for all
  `9,003` Stage-2 clips from `8,998` distinct source videos (`388,173` labeled native-pair decisions) are published
  at [`Ocula-ASP/Ocula-Train`](https://huggingface.co/datasets/Ocula-ASP/Ocula-Train).
