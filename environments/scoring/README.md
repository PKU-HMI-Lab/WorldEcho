# 📊 Scoring Environment

Use Linux x86_64, an NVIDIA GPU, CUDA 12.8, `ffmpeg` and `ffprobe`.
This frozen uv project uses Python 3.12.13 and PyTorch 2.7.1.
WorldSync generation uses its separate Python 3.10.20 environment.

First follow [Weights and Examples](../../docs/release.md) to download resources,
including the Mamba wheel at `third_party/wheels/`.
Prepare SAM3 at `third_party/sam3` with `pyproject.toml` and BPE before `uv sync`.
Use the released SAM3 source `6d6d4d7` and pinned VFIMamba source.
AnyPos inference code is bundled and needs its checkpoint and DINOv2 weights.

Run from the WorldEcho root:

```bash
uv sync --frozen --project environments/scoring --python 3.12.13
uv pip check --python environments/scoring/.venv/bin/python
uv run --frozen --project environments/scoring worldecho evaluate \
  --manifest pretrained/WorldSync/examples/evaluation.jsonl \
  --predictions pretrained/WorldSync/examples/predictions.jsonl \
  --config configs/evaluation.yaml --output runs/scores-reference
```

See [Evaluation](../../docs/evaluation.md) for metrics, configuration and outputs.
