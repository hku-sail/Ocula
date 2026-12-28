# RoboTwin evaluation

Follow the [robotics guide](../../docs/robotics.md) for installation, the
five-field episode manifest and commands. Run from the source checkout with
the [evaluation recipe](../../configs/robotics/eval_robotwin.yaml).
Pass a comma-separated list of distinct identifiers from `CUDA_VISIBLE_DEVICES`
to `--gpus`. Each GPU serves one policy on loopback.

## Resume and identity

Use an immutable policy directory, a clean simulator checkout and a separate
output directory per run. Each server fingerprints the policy after loading.
The launcher checks that fingerprint against its own before starting simulation.
A standalone server can require an expected fingerprint with `--model-id`.
The fingerprint covers JSON, Jinja templates, tokenizer models, `merges.txt`,
`vocab.txt` and the first and last MiB of each safetensors file. Changes in the
middle of a large tensor file can go undetected. Start a new output directory
if the fingerprint changes.

The simulator version is a Git commit with a `-dirty` suffix for tracked edits,
or `unknown` when unavailable. Verify untracked files and external assets
separately. Distinct edits can share the same version string.

The launcher locks the output directory and validates each task and split's
`episodes.jsonl` against the manifest, model ID, simulator version and protocol.
Expert rejections preserve their seed and leave a nonzero exit status. Check
`status.json`, correct the cause and rerun the same command. Only missing or
rejected slots run again. A retry removes the old combined journal before
launching workers. The launcher rebuilds it from task journals once all slots
are present and no worker failed or was interrupted.

## Control and reporting

The evaluation YAML accepts only `control_protocol`, `execute_horizon` and
`window_mode`. The source resolution is 720 × 960 and gaze updates every nine actions.
TOPP uses variable action durations. For a fixed-rate experiment set
`control_protocol` to `fixed` in the config for both runs and the report.
Action count n corresponds to floor(n × 250 / 15) physics ticks.

To import historical per-episode logs, run `scripts.tools.robotwin_manifest`
with `--manifest-out` on the baseline and `--baseline` on subsequent logs.
Use `--metadata` only for verified environment fields. Missing evidence stays
null and prevents a paired comparison. Both arms need the same clean simulator
commit ID. Use the full lowercase Git hash when available. Historical SHA-1
abbreviations of at least seven digits are accepted only as recorded. Verify
their uniqueness separately. Reports reject `unknown` and `-dirty` revisions.

Rates are fractions. The report gives signed B minus A and absolute differences
in percentage points, plus exclusive wins. The percentile interval uses 10,000
paired resamples stratified by task and split. Each episode has equal weight.
