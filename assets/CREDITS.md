# Media & Demo Credits

Ocula's source code is licensed under [Apache-2.0](../LICENSE). The media files in `assets/` are included strictly for noncommercial academic illustration and demonstration.

## `assets/teaser.gif` — Active Sparse Perception Teaser (`horsejump-high`, DAVIS 2016)

`assets/teaser.gif` (`1520 × 670`, `15 fps`, `102` frames) is rendered from the interactive Figure 1 (`#hero-teaser`) on the [Ocula project page](https://ocula-asp.github.io/). The underlying example frames come from the `horsejump-high` sequence of **DAVIS 2016** (*A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation*, F. Perazzi, J. Pont-Tuset, B. McWilliams, L. Van Gool, M. Gross, and A. Sorkine-Hornung, CVPR 2016), distributed under **CC BY-NC 4.0** and used here for noncommercial academic illustration. [DAVIS homepage](https://davischallenge.org/) · [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/Perazzi_A_Benchmark_Dataset_CVPR_2016_paper.html) · [License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)

## `assets/pipeline.gif` — Closed-Loop Acquisition Pipeline (`horsejump-high`, DAVIS 2016)

`assets/pipeline.gif` (`1440 × 792`, `10 fps`, `192` frames) is rendered from the interactive acquisition-loop diagram (`#loop-diagram-card`) on the [Ocula project page](https://ocula-asp.github.io/), using frames from the same `horsejump-high` sequence of **DAVIS 2016** (CC BY-NC 4.0) strictly for noncommercial academic illustration.

## `assets/robotwin-phone.jpg` — Phone Placement (RoboTwin 2.0)

This frame comes from an Ocula-VLA evaluation in the randomized `place_phone_stand` task in [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html). The three views show frame 90 of the same trial. We reconstructed the gaze overlays from the recorded images.

## `assets/robotwin-gaze.jpg` — Gaze Between Action Plans (RoboTwin 2.0)

Figure 9 shows overhead views from the Ocula-VLA phone placement and block stacking trials in [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html). We reconstructed the gaze points and sampling grids from the recorded replay markers. Consecutive columns are nine actions apart.

## `assets/demo.mp4` & `assets/demo_manifest.jsonl` — “Picnic & Guitar” (MotionBench)

“Picnic & Guitar” is the Ocula demo title for MotionBench's `self-collected/jTghLjwGEJiInQAk.mp4`, used by the `OculaPipeline` and `scripts/demo.py` CLI examples in the README. The action-order question and its four choices in `demo_manifest.jsonl` come from annotation `jTghLjwGEJiInQAk_1`. Wenyi Hong and colleagues release MotionBench under **CC BY-NC-SA 4.0**. [Project repository](https://github.com/zai-org/MotionBench) · [Paper](https://arxiv.org/abs/2501.02955) · [Dataset card](https://huggingface.co/datasets/zai-org/MotionBench) · [License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

`demo.mp4` is prepared for noncommercial research: it scales the complete source clip from `1920 × 1080` to `1280 × 720` and retains all `285` frames at `25 fps` (video only, no audio stream). Running `scripts/demo.py` on `demo.mp4` renders the three-panel source / uniform / foveated comparison locally.

The MotionBench authors describe separate redistribution terms for third-party footage. The released annotation for this clip identifies its benchmark ID but does not name the original video creator or a clip-specific license. The Ocula authors approved inclusion of `demo.mp4` for this repository’s noncommercial academic demonstration. [MotionBench supplement, §10](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Hong_MotionBench_Benchmarking_and_CVPR_2025_supplemental.pdf#page=14)
