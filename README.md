<div align="center">

<img src="assets/logo.png" alt="WorldEcho logo" width="140">

# 🌍 WorldEcho

**Do robotic world models really follow actions?**

<p align="center">
  <a href="https://arxiv.org/abs/2608.24885"><img src="https://img.shields.io/badge/arXiv-2608.24885-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1c2b4a" alt="arXiv"></a>
  <a href="https://pku-hmi-lab.github.io/WorldEcho/"><img src="https://img.shields.io/badge/Project-Page-1e7fd3?style=flat&logo=googleearth&logoColor=white&labelColor=1c2b4a" alt="Project Page"></a>
  <a href="https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync"><img src="https://img.shields.io/badge/WorldSync-Code-c01436?style=flat&logo=github&logoColor=white&labelColor=1c2b4a" alt="WorldSync Code"></a>
  <a href="https://huggingface.co/CSCSXX/WorldSync"><img src="https://img.shields.io/badge/Hugging_Face-Weights-d97706?style=flat&logo=huggingface&logoColor=ffd21e&labelColor=1c2b4a" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/CSCSXiang/WorldSync"><img src="https://img.shields.io/badge/ModelScope-Weights-624aff?style=flat&logo=modelscope&logoColor=white&labelColor=1c2b4a" alt="ModelScope"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=1c2b4a" alt="MIT License"></a>
</p>

**English** | [简体中文](README.zh-CN.md)

<img src="assets/pipeline.png" alt="WorldEcho evaluation pipeline" width="1000">

</div>

WorldEcho evaluates action-conditioned world models (ACWMs) against reference
videos for the same actions, including expert and off-expert queries. It combines:

- **Visual integrity**: MUSIQ image quality, VFIMamba motion smoothness,
  SAM3 end-effector visibility and Qwen3-VL arm integrity.
- **Trajectory alignment**: the AnyPos inverse dynamics model (IDM) extracts
  end-effector poses for pose-aware NDTW comparison.
- **Integrity-gated error**: task-macro trajectory error with a fixed penalty
  for visual failures. Lower is better.

## 🤝 Submit Your Model

> [!IMPORTANT]
> **We welcome model integrations through pull requests.** Provide an adapter,
> inference config, dependency instructions and a weight link following the
> [integration guide](docs/add_model.md). We run official tests with the same
> evaluation protocol and publish results on the
> [leaderboard](https://pku-hmi-lab.github.io/WorldEcho/#results).
>
> **The full test set and annotations are not publicly released at this stage.**
> This helps maintain fair comparisons and prevent test data from being used for
> training. The two examples are provided only to check integration and the workflow.

## 🌿 Branches

This repository separates evaluation, model code and the project page into three
independent branches:

| Branch | Contents |
|---|---|
| [`main`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/main) | WorldEcho evaluation core, model adapters and official scoring pipeline (current branch) |
| [`worldsync`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync) | WorldSync training, inference and Wan2.2 integration |
| [`project-web`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/project-web) | Static project page and interactive leaderboard |

## 🔧 Installation

Use Linux x86_64, an NVIDIA GPU, CUDA 12.8, `ffmpeg` and `ffprobe`.
Follow [Weights and Examples](docs/release.md) to download the resources and
prepare SAM3, VFIMamba and the Mamba wheel at the listed paths before installing:

```sh
uv sync --frozen --project environments/scoring --python 3.12.13
uv pip check --python environments/scoring/.venv/bin/python
uv run --frozen --project environments/scoring worldecho --help
```

Tested with uv 0.13.6.

AnyPos inference code is bundled. WorldSync generation uses a separate
Python 3.10.20 uv environment on the `worldsync` branch.

## 🎬 Examples

[Hugging Face](https://huggingface.co/CSCSXX/WorldSync) and
[ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync) host the
pretrained + RoboTwin WorldSync checkpoint, AnyPos weights and two examples.

| Example | Task | Actions |
|---|---|---|
| `example_01` | `lift_pot` | Expert demonstration |
| `example_02` | `adjust_bottle` | Uniform random expanded coverage |

Each example includes three input views, 32 action steps, GT, masks, a reference
prediction and metrics. These demonstrate the workflow, not benchmark performance.
Use the [download, generation and scoring guide](docs/release.md).
The full benchmark and annotations remain private.

## 📊 Evaluation

Score existing predictions with the [manifest formats](docs/evaluation.md):

```sh
uv run --frozen --project environments/scoring worldecho evaluate \
  --manifest queries.jsonl --predictions predictions.jsonl \
  --config configs/evaluation.yaml --output runs/evaluation
```

Use a new output directory. Results include `metrics.jsonl`, `summary.json`
and `status.json`. The summary reports raw NDTW, integrity-gated error and
visual pass rate. All four gates and AnyPos run sequentially in separate processes.
Scoring existing videos does not require WorldSync or Wan weights.

## 🧩 Model Integration

Implement `load` and `generate` using the
[adapter template](examples/adapter_template.py) and [integration guide](docs/add_model.md).
The WorldSync adapter is a reference implementation. Models receive initial
observations, 32 actions, action rate, instruction and seed. Return 32 future
frames, or 33 including the initial observation. GT and masks are not
model inputs. The API is not a sandbox. Official runs of external models require
[isolated generation](docs/add_model.md#official-runs) before trusted scoring.

## 📚 Documentation

- [Weights and Examples](docs/release.md)
- [Evaluation](docs/evaluation.md)
- [Model Integration](docs/add_model.md)
- [External Components](THIRD_PARTY.md)

## 📝 Citation

If you find WorldEcho or WorldSync useful, please cite:

```bibtex
@article{chen2026worldecho,
  title={Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning},
  author={Chen, Sixiang and Liu, Jiaming and Wu, Jixian and Guo, Yichen and Wang, Tinghao and Li, QR and Qian, Siyuan and Co, Peterson and Chen, Hao and Cao, Jiajun and Li, Zhoujian and Zhai, Lingfei and Tang, Jian and Zhang, Shanghang},
  journal={arXiv preprint arXiv:2608.24885},
  year={2026}
}
```

Code uses the [MIT license](LICENSE). External components retain their own licenses.
