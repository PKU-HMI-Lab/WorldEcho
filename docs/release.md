# Weights and Examples

Download files from the links below into the listed directories.
Run commands from the **WorldEcho benchmark root**.
WorldSync weights use Apache-2.0. Code uses MIT.

## Layout

Keep two checkouts next to each other: `WorldEcho/` for the `main` branch and
`WorldSync/` for the `worldsync` branch. The model installation is described in its
README. Put downloaded files under `WorldEcho/pretrained/`:

```text
WorldSync/                         # worldsync branch, separate uv environment
  third_party/Wan2.2/              # Wan source with the reviewed VAE patch
WorldEcho/                         # benchmark branch
  configs/evaluation.yaml          # ready-to-use scoring paths and settings
  configs/worldsync.yaml           # ready-to-use model adapter settings
  pretrained/
    WorldSync/                    # preserve the release repository layout
      checkpoints/
        worldsync-robotwin/
          config.yaml
          dataset_statistics.json
          afe_target_stats.json
          final_model/model.safetensors
        anypos/final.pt
      examples/                   # both examples, manifests and masks
      sources/sam3-6d6d4d7.tar.gz
    Wan2.2-TI2V-5B/                # original Wan base resources
    MUSIQ-SPAQ/musiq_spaq_ckpt-358bb6af.pth
    VFIMamba/ckpt/VFIMamba.pkl
    SAM3/sam3.pt
    Qwen3-VL-8B-Instruct/
    DINOv2-with-registers-base/
  third_party/
    sam3/                         # extracted backup source, including BPE
    VFIMamba/                     # fixed upstream source
    wheels/mamba_ssm-2.2.6.post3-cp312-cp312-linux_x86_64.whl
```

Generation needs the WorldSync checkout, checkpoint and Wan base resources.
Scoring needs AnyPos, MUSIQ, VFIMamba, SAM3, Qwen3-VL and DINOv2 weights,
plus SAM3 and VFIMamba source. AnyPos inference code is bundled.

## Downloads

Preserve filenames and directory structure. Full model directories must include
configuration, tokenizer/processor files and all weight shards.

| Download | Files to save | Destination under `pretrained/` |
|---|---|---|
| WorldSync release: [Hugging Face](https://huggingface.co/CSCSXX/WorldSync/tree/main) / [ModelScope](https://www.modelscope.cn/models/CSCSXiang/WorldSync/files) | `checkpoints/`, `examples/`, `sources/sam3-6d6d4d7.tar.gz` | `WorldSync/` |
| [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) | Full model directory, including T5, VAE and `google/` tokenizer | `Wan2.2-TI2V-5B/` |
| [MUSIQ SPAQ](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/0df2df423c65f6a64209309695f3845727431027/musiq_spaq_ckpt-358bb6af.pth) | `musiq_spaq_ckpt-358bb6af.pth` | `MUSIQ-SPAQ/` |
| [VFIMamba](https://huggingface.co/MCG-NJU/VFIMamba_ckpts/resolve/7c383874883191d240bcc9435590eecc573f1055/ckpt/VFIMamba.pkl) | `VFIMamba.pkl` (full model, not the smaller variant) | `VFIMamba/ckpt/` |
| [SAM3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) | `sam3.pt` (upstream access approval required) | `SAM3/` |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | Full model directory | `Qwen3-VL-8B-Instruct/` |
| [DINOv2 with registers, base](https://huggingface.co/facebook/dinov2-with-registers-base/tree/a1d738ccfa7ae170945f210395d99dde8adb1805) | Full model directory, including `config.json` and `model.safetensors` | `DINOv2-with-registers-base/` |

Use the linked versions. DINOv2 is required by AnyPos. Allow roughly 25 GB for
the WorldSync/AnyPos release and 22 GB for other scoring weights, plus Wan resources.

## Scoring Sources

Download the [Mamba CUDA 12 / PyTorch 2.7 wheel](https://github.com/state-spaces/mamba/releases/download/v2.2.6.post3/mamba_ssm-2.2.6.post3%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl) and save it as
`third_party/wheels/mamba_ssm-2.2.6.post3-cp312-cp312-linux_x86_64.whl`.
Only rename the file to match its package version. Do not unpack or rebuild it.

Prepare sources **before** syncing the scoring environment. Use the released
SAM3 archive because it differs from the available upstream checkout:

```bash
mkdir -p third_party/sam3
tar -xzf pretrained/WorldSync/sources/sam3-6d6d4d7.tar.gz \
  -C third_party/sam3 --strip-components=1
git clone https://github.com/MCG-NJU/VFIMamba.git third_party/VFIMamba
git -C third_party/VFIMamba checkout --detach 8df805eb054cd423e188d509210731cffe9438af
```

`third_party/sam3` must contain `pyproject.toml`, `sam3/model_builder.py` and
`sam3/assets/bpe_simple_vocab_16e6.txt.gz`. The frozen uv project installs from
this exact directory. AnyPos source is already included in WorldEcho.

## Examples

| Example | Task | Actions |
|---|---|---|
| `example_01` | `lift_pot` | Expert demonstration |
| `example_02` | `adjust_bottle` | Uniform random expanded coverage |

Each includes three RGB views, 32 x 20 raw actions, initial state, instruction,
seed 42, GT, masks, a reference prediction and metrics. Videos have 33 frames
at 30 Hz and 320 x 256 resolution. These demonstrate the workflow, not benchmark
performance. GT and masks are never generation inputs.

## Generation

First install the model checkout and its patched Wan source as described in the
model README. Use Linux x86_64, CUDA 12.8, Python 3.10.20, `ffmpeg` and `ffprobe`.
Generation used about 26.2 GB allocated GPU memory during validation, so allow
headroom. Run from the **benchmark root**:

```bash
# The downloaded checkpoint's config refers to these two local paths.
export WORLDSYNC_RELEASE_DIR="$PWD/pretrained/WorldSync"
export WAN_BASE_DIR="$PWD/pretrained/Wan2.2-TI2V-5B"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
uv run --frozen --project ../WorldSync python -m worldecho generate \
  --manifest pretrained/WorldSync/examples/requests.jsonl \
  --model configs/worldsync.yaml \
  --output runs/predictions
```

The variables supply paths for the downloaded checkpoint config. Use a new
output directory. Generation writes lossless videos and `predictions.jsonl`.

## Scoring

Run from the **benchmark root** after placing the scoring weights and sources:

```bash
uv sync --frozen --project environments/scoring --python 3.12.13
uv pip check --python environments/scoring/.venv/bin/python
uv run --frozen --project environments/scoring worldecho evaluate \
  --manifest pretrained/WorldSync/examples/evaluation.jsonl \
  --predictions pretrained/WorldSync/examples/predictions.jsonl \
  --config configs/evaluation.yaml \
  --output runs/scores-reference
```

For your generated videos, use `--predictions runs/predictions/predictions.jsonl`
and a new output such as `--output runs/scores-generated`. The benchmark's
`configs/evaluation.yaml` supplies the default scoring paths, resolved relative
to `configs/`. Download the listed model versions before running the commands.

Successful runs write `status.json` with `complete: true`, per-query metrics and
`summary.json`. The summary reports task-macro raw NDTW, integrity-gated error
and visual pass rate.
