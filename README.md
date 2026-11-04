<div align="center">

<img src="assets/logo.png" alt="WorldSync logo" width="140">

# 🌐 WorldSync

**Aligning robotic world models with actions.**

<p align="center">
  <a href="https://arxiv.org/abs/2608.24885"><img src="https://img.shields.io/badge/arXiv-2608.24885-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1c2b4a" alt="arXiv"></a>
  <a href="https://pku-hmi-lab.github.io/WorldEcho/"><img src="https://img.shields.io/badge/Project-Page-1e7fd3?style=flat&logo=googleearth&logoColor=white&labelColor=1c2b4a" alt="Project Page"></a>
  <a href="https://github.com/PKU-HMI-Lab/WorldEcho/tree/main"><img src="https://img.shields.io/badge/WorldEcho-Benchmark-c4510f?style=flat&logo=github&logoColor=white&labelColor=1c2b4a" alt="WorldEcho Benchmark"></a>
  <a href="https://huggingface.co/CSCSXX/WorldSync"><img src="https://img.shields.io/badge/Hugging_Face-Weights-d97706?style=flat&logo=huggingface&logoColor=ffd21e&labelColor=1c2b4a" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/CSCSXiang/WorldSync"><img src="https://img.shields.io/badge/ModelScope-Weights-624aff?style=flat&logo=modelscope&logoColor=white&labelColor=1c2b4a" alt="ModelScope"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=1c2b4a" alt="MIT License"></a>
</p>

<img src="assets/method.png" alt="WorldSync method overview" width="1000">

</div>

WorldSync improves action following through expanded action coverage,
the Action-Forcing Expert (AFE) and Intervention-Effect (IE) supervision.
Our implementation uses the **Wan2.2-TI2V-5B** video backbone with Action AdaLN
conditioning to generate future video from current observations and actions.

## 🌿 Branches

This repository separates evaluation, model code and the project page into three
independent branches:

| Branch | Contents |
|---|---|
| [`main`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/main) | WorldEcho evaluation core, model adapters and official scoring pipeline |
| [`worldsync`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync) | WorldSync training, inference and Wan2.2 integration (current branch) |
| [`project-web`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/project-web) | Static project page and interactive leaderboard |

<a id="installation"></a>

## 🔧 Installation

Use Linux x86_64, an NVIDIA GPU, CUDA 12.8, `ffmpeg` and `ffprobe`.
The frozen uv environment uses Python 3.10.20 and PyTorch 2.7.1.

```bash
git clone -b worldsync https://github.com/PKU-HMI-Lab/WorldEcho.git WorldSync
cd WorldSync
uv sync --frozen --python 3.10.20
uv pip check --python .venv/bin/python
git clone https://github.com/Wan-Video/Wan2.2.git third_party/Wan2.2
git -C third_party/Wan2.2 checkout --detach 1ea34ff48f87168174e12956e200b1d908b1c5ff
uv run --frozen python scripts/setup_wan.py
```

Tested with uv 0.13.6.

The setup script applies the VAE cache patch required by DeepSpeed without
changing model parameters. Keep the pinned Wan source and run setup before use.

## 📦 Weights and Examples

Download the pretrained + RoboTwin checkpoint, AnyPos weights and two examples
from [Hugging Face](https://huggingface.co/CSCSXX/WorldSync) or
[ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync).

| Example | Task | Actions |
|---|---|---|
| `example_01` | `lift_pot` | Expert demonstration |
| `example_02` | `adjust_bottle` | Uniform random expanded coverage |

Follow [Weights and Examples](docs/release.md) for local paths, generation and
WorldEcho scoring. Generation needs no training dataset. AnyPos is the inverse
dynamics model used by WorldEcho for trajectory extraction, separate from AFE.
These examples demonstrate the workflow, not benchmark performance.

## 🏋️ Training

Follow the [training guide](docs/training.md) to prepare datasets, intervention
pairs and AFE statistics before launching. The supplied `worldsync_sim.yaml`
uses the `robotwin` data entry with 50 tasks, AFE and IE enabled.

```bash
uv run --frozen accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero3_bf16_wanworld_k32.yaml \
  --num_processes 8 starVLA/training/train_starvla.py \
  --config_yaml worldsync.local.yaml
```

Create and configure `worldsync.local.yaml` as described in the guide.
The launcher uses eight GPUs on one node with ZeRO-3.

## 🎬 Video Inference

Use the [generation commands](docs/release.md#generation) for the release examples.
For a trajectory from your own LeRobot dataset, follow the
[replay instructions](docs/training.md#inference). Keep the checkpoint's
`config.yaml`, `dataset_statistics.json` and AFE target statistics together.
Inference uses training normalization statistics.

Evaluate generated videos with the [WorldEcho core](https://github.com/PKU-HMI-Lab/WorldEcho)
in its separate scoring environment.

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

## 🙏 Acknowledgements

This code builds on [starVLA](https://github.com/starVLA/starVLA) and retains its
[Paper (arXiv)](https://arxiv.org/abs/2608.24885) | [Project page](https://pku-hmi-lab.github.io/WorldEcho/) | [WorldEcho benchmark (`main`)](https://github.com/PKU-HMI-Lab/WorldEcho/tree/main) | [Hugging Face](https://huggingface.co/CSCSXX/WorldSync) | [ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync) | [MIT license](LICENSE). The Isaac-GR00T dataloader files listed in
[THIRD_PARTY.md](THIRD_PARTY.md) remain Apache-2.0. Rotation conversions use
[PyTorch3D](THIRD_PARTY.md). WorldSync weights use Apache-2.0.
