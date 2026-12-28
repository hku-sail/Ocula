<div align="center">

# Ocula: Active Sparse Perception Makes Better Visual Encoders

**Bixing Wu**<sup>1,\*</sup> &nbsp;·&nbsp; **Chenghan Yang**<sup>2,\*</sup> &nbsp;·&nbsp; **Lihe Yang**<sup>1</sup> &nbsp;·&nbsp; **Yujia Zhang**<sup>1</sup> &nbsp;·&nbsp; **Xiaoyang Wu**<sup>1,&dagger;</sup> &nbsp;·&nbsp; **Hengshuang Zhao**<sup>1,&ddagger;</sup>

<sup>1</sup> The University of Hong Kong &nbsp;&nbsp; <sup>2</sup> Tsinghua University

<sub><sup>\*</sup> Equal contribution &nbsp;·&nbsp; <sup>&dagger;</sup> Project lead &nbsp;·&nbsp; <sup>&ddagger;</sup> Corresponding author</sub>

<br />

[![Project Page](https://img.shields.io/badge/Project_Page-ocula--asp.github.io-2C6EE2?style=flat-square)](https://ocula-asp.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.02359-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.02359)
[![HF 8B](https://img.shields.io/badge/HF_Checkpoints-Ocula--Qwen3--VL--8B-D97706?style=flat-square)](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-8B)
[![HF 4B](https://img.shields.io/badge/HF_Checkpoints-Ocula--Qwen3--VL--4B-D97706?style=flat-square)](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-Ocula--Train-10B981?style=flat-square)](https://huggingface.co/datasets/Ocula-ASP/Ocula-Train)
[![HF Collection](https://img.shields.io/badge/HF_Collection-Ocula-F59E0B?style=flat-square)](https://huggingface.co/collections/Ocula-ASP/ocula-6b115964a830efa7fab9bd80)
[![License](https://img.shields.io/badge/License-Apache--2.0-4B5563?style=flat-square)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/hku-sail/Ocula/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/hku-sail/Ocula/actions/workflows/ci.yml)

</div>

---

<p align="center">
  <img alt="Ocula: Active Sparse Perception" src="assets/teaser.gif" width="96%">
</p>

## Overview

Human vision builds a rich understanding of the world by gathering detail as we direct our gaze over time. Visual encoders that process video as uniform dense grids must trade off spatial resolution, sampling frequency, and temporal span. In **active sparse perception**, a visual encoder uses its own sparse observations to decide where to look next. **Ocula** learns to predict the next gaze point. Gaze-guided foveated sampling preserves fine detail near that point and coarse coverage of the full frame under a fixed patch budget.

At matched input-patch and visual-token budgets, Ocula outperforms sparse uniform encoding on **six of eight video QA benchmarks**. On Perception Test, it reaches **68.53%** accuracy compared with `69.05%` for dense uniform encoding, using about `75%` fewer input patches and visual tokens.

For closed-loop manipulation, our vision-language-action policy **Ocula-VLA** achieves **93.78%** success across [50 simulated RoboTwin tasks](#closed-loop-manipulation-on-robotwin), compared with `87.42%` for our StarVLA baseline.

## Method

<p align="center">
  <img alt="Ocula closed-loop acquisition pipeline" src="assets/pipeline.gif" width="96%">
</p>

At each step $t$, an observation consists of two temporally ordered frames $I_t = (I_{t,1}, I_{t,2})$. Before encoding, the warp $\mathcal{W}$ maps a regular `64`-patch grid to source coordinates using a boundary-preserving Moser-type density flow under a Cauchy density profile centered at the gaze point $g_t \in [0, 1]^2$, concentrating samples near the gaze while retaining full-frame coverage. A single pass through the LoRA-adapted Qwen3-VL visual encoder (`55.5 GFLOPs`) supplies intermediate features $F_t$ (from ViT blocks 8 and 14) for a `2.72M`-parameter recurrent gaze predictor (`0.9 ms`) to select the next gaze point $g_{t+1}$, while its `2×2`-merged visual outputs $Z_t$ (`16` tokens per pair) accumulate into a question-independent video representation $\mathcal{V}_T$ reused by the frozen language model across queries. Architectural and CUDA Graph runtime details are in [docs/architecture.md](docs/architecture.md).

## Install

Ocula requires **Python >= 3.11** and **PyTorch >= 2.8** (tested with CUDA 12.8, PyTorch `2.8.0`, and Transformers `4.57.6`):

```bash
git clone https://github.com/hku-sail/Ocula.git && cd Ocula
conda create -n ocula python=3.11 -y && conda activate ocula
pip install -r requirements.txt
pip install -e .
```

For manifest builders, tests, and optional W&B logging: `pip install -e ".[dev,data,wandb]"`.

Install from this checkout in editable mode, as above: the CLI entry points (`python -m scripts.<name>`) and the YAML files under `configs/` are used from the repository root.

Inference expects a CUDA GPU; CPU execution (`device="cpu"`, which selects the `reference` runtime) is intended for tests. For video QA, the first `OculaPipeline.from_pretrained` call downloads the pinned base model and the Ocula weights: `16.34 GiB` (14 files) plus about `78 MiB` for `8B`, which peaks at `16.58 GiB` of allocated GPU memory (NVIDIA L40S, `bfloat16`, `fast` runtime); `8.28 GiB` (12 files) plus about `65 MiB` for `4B`, which fits on `12`–`16 GiB` GPUs.

For **Ocula-VLA**, install the optional policy dependencies from the checkout containing [`ocula_vla/`](ocula_vla/).

```bash
python -m pip install -e ".[vla]"
```

For closed-loop evaluation, run the [RoboTwin client](integrations/robotwin/README.md) in a separate Python 3.10 simulator environment. The client runs without PyTorch. See the [robotics guide](docs/robotics.md) for setup and training.

## Quick Start

### Video Question Answering (Python API)

`OculaPipeline.from_pretrained` automatically downloads the pinned Qwen3-VL base model and the Ocula weights. Call `observe()` once per video without a question, then reuse the resulting representation across multiple-choice and open-ended queries:

```python
from ocula import OculaPipeline

pipe = OculaPipeline.from_pretrained("Ocula-ASP/Ocula-Qwen3-VL-8B")
rep = pipe.observe("assets/demo.mp4")  # question-independent acquisition

mcq = pipe.ask(
    rep,
    "What sequence of actions follows after the man laughs?",
    options=[
        "A. The blonde woman lowers her head, and the man looks up to the upper left",
        "B. The man stops strumming, and the blonde woman looks directly at the camera",
        "C. The man turns his gaze to the guitar, and the black-haired girl speaks",
        "D. The black-haired girl laughs, and the man stops playing guitar",
    ],
)
print(mcq.answer)  # -> A

open_ended = pipe.ask(rep, "Where are the three people sitting?", max_new_tokens=96)
print(open_ended.answer)
```

Pass `"Ocula-ASP/Ocula-Qwen3-VL-4B"` to load the 4B model; the aliases `"8B"` and `"4B"` also work. `rep.fixations` holds the question-independent gaze trajectory, one step per frame pair, with the gaze point in normalized source-frame coordinates:

```python
for step in rep.fixations[:4]:
    x, y = step.fixation  # (0.5, 0.5) is the frame center
    print(f"t={step.time:.1f}s gaze=({x:.2f}, {y:.2f}) episode_start={step.reset}")
```

### Demo CLI

Run inference and export a three-panel (`source` / `uniform` / `Ocula`) comparison GIF or MP4 on the bundled `assets/demo.mp4` clip or your own video:

```bash
python -m scripts.demo --model 8B --video assets/demo.mp4 \
  --question "What sequence of actions follows after the man laughs?" \
  --options "A. The blonde woman lowers her head, and the man looks up to the upper left" \
            "B. The man stops strumming, and the blonde woman looks directly at the camera" \
            "C. The man turns his gaze to the guitar, and the black-haired girl speaks" \
            "D. The black-haired girl laughs, and the man stops playing guitar" \
  --out-gif outputs/demo.gif --out-json outputs/answer.json --panel-width 350 --fps 10

python -m scripts.demo --model 8B --video assets/demo.mp4 \
  --question "Where are the three people sitting?" --max-new-tokens 96
```

### Robot Manipulation

Load a local [policy export](docs/robotics.md#policy-co-training-1125k-steps) and call `reset()` once per episode. By default, each of the three cameras supplies a `720 × 960 × 3` RGB array (`uint8`).

```python
import numpy as np
from ocula_vla import OculaVLAPolicy

policy = OculaVLAPolicy.from_pretrained("runs/q99/policy", device="cuda:0", local_files_only=True)
policy.reset("Lift the pot.")

images = np.stack([cam_high, cam_left_wrist, cam_right_wrist])  # Overhead, left wrist, right wrist
action = policy.step(images, executed_actions=0)
```

Each `step()` returns one 14-dimensional command for both arms. On each call, pass the latest images and the number of actions executed so far in the episode.

## Model Zoo & Training Data

**Video question answering**

| Model | Base Backbone | Gaze Predictor | Weights | License |
| --- | --- | ---: | --- | --- |
| `Ocula-Qwen3-VL-8B` | `Qwen/Qwen3-VL-8B-Instruct` | 2.72M | [Ocula-ASP/Ocula-Qwen3-VL-8B](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-8B) | Apache-2.0 |
| `Ocula-Qwen3-VL-4B` | `Qwen/Qwen3-VL-4B-Instruct` | 2.59M | [Ocula-ASP/Ocula-Qwen3-VL-4B](https://huggingface.co/Ocula-ASP/Ocula-Qwen3-VL-4B) | Apache-2.0 |

Each checkpoint repository provides `vision_lora.pt` (Stage-1 rank-32 LoRA on every visual block and merger: 27 blocks for `8B`, 24 for `4B`) and `predictor.pt` (Stage-2 recurrent gaze predictor); `from_pretrained` also loads a local directory with these two files, such as your own trained checkpoints. Two-stage training annotations—`142,108` Stage-1 multiple-choice questions on `13,091` clips and `388,173` Stage-2 ranked teacher gaze decisions across `9,003` clips (`8,998` source videos disjoint from Core8)—are hosted at [Ocula-ASP/Ocula-Train](https://huggingface.co/datasets/Ocula-ASP/Ocula-Train) under CC BY-NC 4.0.

**Robot manipulation**

| Policy | Base Backbone | Action Scaling | Weights |
| --- | --- | --- | --- |
| Ocula-VLA | `Qwen/Qwen3-VL-4B-Instruct` | [Min–max](configs/robotics/policy_cotrain_min_max.yaml) | Unreleased |
| **Ocula-VLA** | `Qwen/Qwen3-VL-4B-Instruct` | [Percentile (default)](configs/robotics/policy_cotrain_q99.yaml) | Unreleased |

Use the action statistics saved with each policy. [Robotics training](docs/robotics.md) requires robot demonstrations and gaze labels. `Ocula-Train` covers video QA only.

## Results & Efficiency

We evaluate Ocula across **8 video QA benchmarks** (`39,141` multiple-choice questions on `12,993` clips). Acquisition is question-independent: a video representation is acquired once per clip (`64` nominal input patches and `16` LLM visual tokens per frame pair at $\alpha = 0.43$, `0.6 s` nominal pair interval) and reused for all questions on that clip.

### Comparison with Token Pruning & Patch Selection Systems (Table 1)

Token pruning methods encode `256` patches per pair (`226.7 GFLOPs`) before reducing the sequence to `16` (`1×`) LLM visual tokens; `AutoGaze` and `OneVision` run on their native backbones under Ocula's per-video token cap:

| Method | Patches | Tokens | HRVideoBench | MME-VideoOCR | Perception Test | TOMATO | MotionBench | TempCompass | NExT-QA | Video-MME |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Dense Uniform* | *256* | *4×* | *51.50* | *56.32* | *69.05* | *33.56* | *57.75* | *72.59* | *81.78* | *68.26* |
| Average Pooling | 256 | 1× | 48.50 | 46.98 | 62.89 | 30.39 | 53.12 | **71.39** | 78.58 | 62.96 |
| Medoid Selection | 256 | 1× | 50.50 | 49.93 | 66.18 | 31.20 | 55.14 | 70.70 | 79.75 | 63.96 |
| Random Drop | 256 | 1× | 51.50 | 49.66 | 66.93 | 29.51 | 53.95 | 69.18 | 79.51 | 64.15 |
| EVS | 256 | 1× | 52.50 | **53.02** | 66.54 | 30.12 | 54.42 | 69.11 | 79.34 | **66.19** |
| DivPrune | 256 | 1× | 53.00 | 50.55 | 66.51 | 30.80 | 55.07 | 69.18 | 79.57 | 65.48 |
| V-CAST | 256 | 1× | **53.50** | 49.73 | 66.83 | 30.73 | 54.54 | 69.81 | 79.17 | 64.33 |
| AutoGaze | 144 | 1× | 49.50 | 43.20 | 58.06 | 25.00 | 48.34 | 58.42 | 76.33 | 53.85 |
| OneVision | 64 | 1× | 48.00 | 44.51 | 60.31 | 28.37 | 52.65 | 69.30 | 79.26 | 58.96 |
| **Ocula (Ours)** | **64** | **1×** | 50.50 | 49.31 | **68.53** | **34.57** | **56.46** | 70.25 | **80.09** | 62.30 |

At `1/4` the visual patches, Ocula comes within `0.52` percentage points of `4×` Dense Uniform on Perception Test (`68.53%` vs. `69.05%`), exceeds every token pruning baseline on Perception Test, TOMATO (`+3.37` percentage points, surpassing `4×` Dense Uniform), MotionBench, and NExT-QA, and beats `AutoGaze` and `OneVision` on **all 8** benchmarks.

### Gaze Placement at a Fixed 64-Patch Budget (Table 2)

`Uniform` uses the pretrained Qwen3-VL-8B weights; `Center`, `Random`, and `Ocula` share the adapted visual encoder, warp, patch budget, and frame schedule, isolating the contribution of learned gaze:

| Method | Patches | Tokens | HRVideoBench | MME-VideoOCR | Perception Test | TOMATO | MotionBench | TempCompass | NExT-QA | Video-MME |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 64 | 1× | **51.00** | 45.47 | 62.22 | 30.59 | 53.02 | 69.75 | 76.93 | **62.44** |
| Center | 64 | 1× | 49.00 | 46.36 | 66.79 | 33.83 | 55.64 | 69.49 | 79.16 | 61.37 |
| Random | 64 | 1× | 48.00 | 48.28 | 66.78 | 33.69 | 55.76 | **70.76** | 79.19 | 61.96 |
| **Ocula (Ours)** | **64** | **1×** | 50.50 | **49.31** | **68.53** | **34.57** | **56.46** | 70.25 | **80.09** | 62.30 |

Ocula outperforms `Center` on **all 8** benchmarks, `Random` on **7 of 8**, and `Uniform` on **6 of 8** (`+6.31` percentage points on Perception Test, and `+9.50` over `Center` on MME-VideoOCR text grounding).

<details>
<summary><b>Results with Ocula-Qwen3-VL-4B</b> (paper Table C.5)</summary>

<br />

Video QA accuracy (%) with the Qwen3-VL-4B backbone at the same 64-patch budget. `Uniform` uses the pretrained weights; `Center`, `Random`, and `Ocula` share the adapted visual encoder and warp ([paper, Appendix C.4](https://arxiv.org/html/2612.02359v1#A3.SS4)):

| Method | HRVideoBench | MME-VideoOCR | Perception Test | TOMATO | MotionBench | TempCompass | NExT-QA | Video-MME |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 47.00 | 43.06 | 59.60 | 28.77 | 51.73 | **68.29** | 75.54 | 60.48 |
| Center | 47.50 | 43.06 | 65.02 | 32.14 | 56.21 | 67.34 | 78.11 | 60.15 |
| Random | 46.50 | 42.93 | 65.71 | 32.01 | 55.99 | 66.84 | 77.86 | 60.19 |
| **Ocula (Ours)** | **48.00** | **43.75** | **66.77** | **33.69** | **56.29** | 67.34 | **78.81** | **60.59** |

</details>

### Visual Computation & Latency (Table 3)

Measured on one NVIDIA RTX 4090 (`bfloat16`, batch size 1, excluding video decoding). `Patches`, `GFLOPs`, `Vision`, and `Selector` are per frame pair; `Answer` is per question:

| Method | Patches | GFLOPs | Vision (ms) | Selector (ms) | Answer (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Dense Uniform* | *256* | *226.7* | *16.4* | *—* | *355* |
| Average Pooling | 256 | 226.7 | 16.4 | 0.5 | 141 |
| Medoid Selection | 256 | 226.7 | 16.3 | 0.7 | 141 |
| Random Drop | 256 | 226.7 | 16.3 | 0.4 | 140 |
| EVS | 256 | 226.7 | 16.4 | — | 150 |
| DivPrune | 256 | 226.7 | 16.3 | 1.6 | 141 |
| V-CAST | 256 | 226.7 | 16.2 | — | 168 |
| Uniform | 64 | 55.3 | 13.7 | — | 142 |
| **Ocula (Ours)** | **64** | **55.5** | **17.9** | **0.9** | **141** |

Ocula uses **75.5% fewer visual FLOPs** per frame pair than dense encoding and token pruning (`55.5` vs. `226.7 GFLOPs`), adds `0.9 ms` for recurrent gaze prediction, and answers each question `2.5×` faster than Dense Uniform (`141` vs. `355 ms`). Evaluation and profiling commands are in [docs/reproduction.md](docs/reproduction.md).

### Closed-Loop Manipulation on RoboTwin

We evaluate Ocula-VLA on 50 simulated bimanual tasks in [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html). The policy uses Qwen3-VL-4B-Instruct with an [OFT](https://roboticsproceedings.org/rss21/p017.html)-style action head. It updates gaze independently in each of three views every `9` actions and replans every `36` actions. All policies pass `192` visual tokens per plan to the language model. Ocula-VLA also encodes images between plans.

By default, we scale each joint command using its 1st and 99th percentiles. We also train a variant with the same min–max scaling as [StarVLA](https://arxiv.org/abs/2604.05014).

**Table 4. RoboTwin success rates (%).** Each policy attempts `100` clean and `100` randomized trials per task (`10,000` trials in total). *Other 48* excludes the bell and alarm clock. Small numbers show each score minus the default Ocula-VLA score in percentage points.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2">Action scaling</th>
      <th colspan="2">LLM visual tokens</th>
      <th colspan="3">All 50 tasks ↑</th>
      <th colspan="3">Other 48 tasks ↑</th>
    </tr>
    <tr>
      <th>Per view</th><th>Per plan</th>
      <th>Clean</th><th>Randomized</th><th>Mean</th>
      <th>Clean</th><th>Randomized</th><th>Mean</th>
    </tr>
  </thead>
  <tbody>
    <tr align="center">
      <td align="left">StarVLA</td><td>Min–max</td><td>64</td><td>192</td>
      <td>86.70<br><sub>−7.10</sub></td><td>88.14<br><sub>−5.62</sub></td><td>87.42<br><sub>−6.36</sub></td>
      <td>90.29<br><sub>−3.25</sub></td><td>91.75<br><sub>−1.75</sub></td><td>91.02<br><sub>−2.50</sub></td>
    </tr>
    <tr align="center">
      <td align="left">Ocula-VLA</td><td>Min–max</td><td>64</td><td>192</td>
      <td>91.74<br><sub>−2.06</sub></td><td>92.58<br><sub>−1.18</sub></td><td>92.16<br><sub>−1.62</sub></td>
      <td>91.40<br><sub>−2.15</sub></td><td>92.27<br><sub>−1.23</sub></td><td>91.83<br><sub>−1.69</sub></td>
    </tr>
    <tr align="center">
      <td align="left"><strong>Ocula-VLA</strong></td><td>Percentile</td><td>64</td><td>192</td>
      <td><strong>93.80</strong></td><td><strong>93.76</strong></td><td><strong>93.78</strong></td>
      <td><strong>93.54</strong></td><td><strong>93.50</strong></td><td><strong>93.52</strong></td>
    </tr>
  </tbody>
</table>

Ocula-VLA outperforms StarVLA by **6.36** percentage points with percentile scaling and **4.74** points with min–max scaling. Excluding the bell and alarm clock tasks reduces these gains to **2.50** and **0.81** points, respectively.

We compared complete policies with matched starting seeds. Instructions could differ, and the comparison does not isolate the effect of gaze placement. These runs extend the [video QA preprint](https://arxiv.org/abs/2612.02359v1) and have yet to be reproduced with this release. See the [RoboTwin evaluation guide](docs/robotics.md#robotwin-classic-integration--paired-evaluation).

## Documentation

Further guides: [Benchmark Reproduction](docs/reproduction.md) · [Two-Stage Training](docs/training.md) · [Robotics & Ocula-VLA](docs/robotics.md) · [Architecture & Runtime](docs/architecture.md) · [Offline Gaze Teacher Protocol](configs/teacher/README.md) · [Development & Tests](docs/architecture.md#6-development--tests).

## License

The code and released model weights (`Ocula-Qwen3-VL-8B` and `Ocula-Qwen3-VL-4B`) are licensed under [Apache-2.0](LICENSE). Training annotations ([`Ocula-Train`](https://huggingface.co/datasets/Ocula-ASP/Ocula-Train)) are released under **CC BY-NC 4.0** (source videos are obtained separately from upstream providers). Third-party attributions are listed in [NOTICE](NOTICE) and [assets/CREDITS.md](assets/CREDITS.md).

## Acknowledgements

Ocula builds upon [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://github.com/huggingface/transformers), and [PEFT](https://github.com/huggingface/peft). We thank the authors of HRVideoBench, MME-VideoOCR, Perception Test, TOMATO, MotionBench, TempCompass, NExT-QA, Video-MME, LLaVA-Video, ViCaS, and ST-Evidence-Instruct for making their benchmarks and annotations publicly available.

For robot manipulation, we thank the authors of [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html), [StarVLA](https://arxiv.org/abs/2604.05014), and [OpenVLA-OFT](https://roboticsproceedings.org/rss21/p017.html).

## Citation

If you find _Ocula_ useful to your research, please cite our work as an acknowledgment:

```bib
@article{wu2026ocula,
  title     = {Ocula: Active Sparse Perception Makes Better Visual Encoders},
  author    = {Wu, Bixing and Yang, Chenghan and Yang, Lihe and
               Zhang, Yujia and Wu, Xiaoyang and Zhao, Hengshuang},
  journal   = {arXiv preprint arXiv:2612.02359},
  year      = {2026},
  url       = {https://arxiv.org/abs/2612.02359}
}
```
