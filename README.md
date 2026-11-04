# 🌐 WorldEcho and WorldSync

<p>
  <a href="https://arxiv.org/abs/2608.24885"><img src="https://img.shields.io/badge/arXiv-2608.24885-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1c2b4a" alt="arXiv"></a>
  <a href="https://pku-hmi-lab.github.io/WorldEcho/"><img src="https://img.shields.io/badge/Project-Page-1e7fd3?style=flat&logo=googleearth&logoColor=white&labelColor=1c2b4a" alt="Project Page"></a>
  <a href="https://github.com/PKU-HMI-Lab/WorldEcho/tree/main"><img src="https://img.shields.io/badge/WorldEcho-Benchmark-c4510f?style=flat&logo=github&logoColor=white&labelColor=1c2b4a" alt="WorldEcho Benchmark"></a>
  <a href="https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync"><img src="https://img.shields.io/badge/WorldSync-Code-c01436?style=flat&logo=github&logoColor=white&labelColor=1c2b4a" alt="WorldSync Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=1c2b4a" alt="MIT License"></a>
</p>

Static project page for WorldEcho and WorldSync.

## 🌿 Branches

| Branch | Contents |
|---|---|
| [`main`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/main) | WorldEcho evaluation core, model adapters and official scoring pipeline |
| [`worldsync`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/worldsync) | WorldSync training, inference and Wan2.2 integration |
| [`project-web`](https://github.com/PKU-HMI-Lab/WorldEcho/tree/project-web) | Static project page and interactive leaderboard (current branch) |

## 📦 Weights and Examples

The pretrained + RoboTwin WorldSync checkpoint, AnyPos weights and two examples
are hosted on [Hugging Face](https://huggingface.co/CSCSXX/WorldSync) and
[ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync).
See [Weights and Examples](docs/release.md) for downloads, inference and scoring.
The full benchmark remains private.

## 🖥️ Preview

Run from this directory:

```bash
uv run --no-project --python 3.12 python -m http.server 8000
```

Open `http://localhost:8000`.

Edit author/resource links in `site.config.js` and qualitative examples in
`assets/rollout-demo/catalog.json`. Check the page visually after edits.
