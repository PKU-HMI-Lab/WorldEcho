<div align="center">

<img src="assets/logo.png" alt="WorldEcho 标志" width="140">

# 🌍 WorldEcho

**机器人世界模型真的跟随动作吗？**

<p align="center">
  <a href="https://arxiv.org/abs/2608.24885"><img src="https://img.shields.io/badge/arXiv-2608.24885-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1c2b4a" alt="arXiv"></a>
  <a href="https://pku-hmi-lab.github.io/WorldEcho/"><img src="https://img.shields.io/badge/Project-Page-1e7fd3?style=flat&logo=googleearth&logoColor=white&labelColor=1c2b4a" alt="项目主页"></a>
  <a href="https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync"><img src="https://img.shields.io/badge/WorldSync-Code-c01436?style=flat&logo=github&logoColor=white&labelColor=1c2b4a" alt="WorldSync 代码"></a>
  <a href="https://huggingface.co/CSCSXX/WorldSync"><img src="https://img.shields.io/badge/Hugging_Face-Weights-d97706?style=flat&logo=huggingface&logoColor=ffd21e&labelColor=1c2b4a" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/CSCSXiang/WorldSync"><img src="https://img.shields.io/badge/ModelScope-Weights-624aff?style=flat&logo=modelscope&logoColor=white&labelColor=1c2b4a" alt="ModelScope"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=1c2b4a" alt="MIT 许可证"></a>
</p>

[English](README.md) | **简体中文**

<img src="assets/pipeline.png" alt="WorldEcho 评测流程" width="1000">

</div>

WorldEcho 将动作条件世界模型（ACWM）的预测与同一动作对应的参考视频比较，
覆盖专家动作和非专家动作，包含以下三部分：

- **视觉完整性**：MUSIQ 图像质量、VFIMamba 运动平滑度、
  SAM3 末端执行器可见性和 Qwen3-VL 机械臂完整性。
- **轨迹对齐**：通过 AnyPos 逆动力学模型（IDM）提取末端位姿，
  使用姿态感知 NDTW 比较轨迹。
- **完整性门控误差**：按任务宏平均汇总轨迹误差，对视觉失败赋予固定惩罚。
  数值越低越好。

## 🤝 提交模型与官方评测

> [!IMPORTANT]
> **欢迎通过 PR 集成你的模型。** 请按照[接入指南](docs/add_model.md)提供适配器、
> 推理配置、依赖说明和权重链接。我们会使用统一评测流程进行官方测试，
> 并在[榜单](https://pku-hmi-lab.github.io/WorldEcho/#results)公布结果。
>
> **现阶段暂不公开完整测试集及标注，以维护公平比较，防止测试数据被用于训练。**
> 两条示例仅用于验证模型接入和运行流程。

## 🌿 分支说明

本仓库将评测框架、模型代码和项目主页分别放在三个独立分支中：

| 分支 | 内容 |
|---|---|
| [`main`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/main) | WorldEcho 评测核心、模型适配器与官方评分流程（当前分支） |
| [`worldsync`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync) | WorldSync 训练、推理代码与 Wan2.2 集成 |
| [`project-web`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/project-web) | 静态项目主页与交互式榜单 |

## 🔧 安装

使用 Linux x86_64、NVIDIA GPU、CUDA 12.8、`ffmpeg` 和 `ffprobe`。
先按[权重与示例指南](docs/release.md)下载资源，
将 SAM3、VFIMamba 和 Mamba wheel 放到指南指定的路径，再安装环境：

```sh
uv sync --frozen --project environments/scoring --python 3.12.13
uv pip check --python environments/scoring/.venv/bin/python
uv run --frozen --project environments/scoring worldecho --help
```

使用 uv 0.13.6 测试通过。

AnyPos 推理源码已内置。WorldSync 推理使用 `worldsync` 分支中
独立的 Python 3.10.20 uv 环境。

## 🎬 示例

[Hugging Face](https://huggingface.co/CSCSXX/WorldSync) 和
[ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync) 提供
预训练加 RoboTwin 后训练的 WorldSync checkpoint、AnyPos 权重和两条示例。

| 示例 | 任务 | 动作 |
|---|---|---|
| `example_01` | `lift_pot` | 专家演示 |
| `example_02` | `adjust_bottle` | 均匀随机扩展动作 |

每条示例包含三视角输入、32 步动作、GT、掩码、参考预测和分数。
示例用于演示流程，不代表完整评测表现。操作步骤见[下载、推理与评分指南](docs/release.md)。
完整评测数据与标注保持私有。

## 📊 评测

按[清单格式](docs/evaluation.md)准备输入，为已有预测评分：

```sh
uv run --frozen --project environments/scoring worldecho evaluate \
  --manifest queries.jsonl --predictions predictions.jsonl \
  --config configs/evaluation.yaml --output runs/evaluation
```

使用新的输出目录。结果包含 `metrics.jsonl`、`summary.json` 和 `status.json`。
汇总结果报告原始 NDTW、完整性门控误差和视觉通过率。
四项门控与 AnyPos 在独立进程中顺序执行。
只评分已有视频时，无需 WorldSync 或 Wan 权重。

## 🧩 模型接入

按照[适配器模板](examples/adapter_template.py)和[接入指南](docs/add_model.md)
实现 `load` 和 `generate`。WorldSync 适配器可作为参考。
模型接收初始观测、32 步动作、动作频率、指令和随机种子，返回 32 帧未来画面，
或包含初始观测的 33 帧。GT 与掩码不是模型输入。
接口不提供沙箱隔离。外部模型的官方测试须先在
[隔离环境中生成](docs/add_model.md#official-runs)，再由可信评测环境评分。

## 📚 文档

- [权重与示例](docs/release.md)
- [评测](docs/evaluation.md)
- [模型接入](docs/add_model.md)
- [外部组件](THIRD_PARTY.md)

## 📝 引用

如果 WorldEcho 或 WorldSync 对你的研究有帮助，请引用：

```bibtex
@article{chen2026worldecho,
  title={Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning},
  author={Chen, Sixiang and Liu, Jiaming and Wu, Jixian and Guo, Yichen and Wang, Tinghao and Li, QR and Qian, Siyuan and Co, Peterson and Chen, Hao and Cao, Jiajun and Li, Zhoujian and Zhai, Lingfei and Tang, Jian and Zhang, Shanghang},
  journal={arXiv preprint arXiv:2608.24885},
  year={2026}
}
```

代码使用 [MIT 许可证](LICENSE)，外部组件保留各自许可证。
