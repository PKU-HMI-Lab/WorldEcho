# Training

Run from the repository root after [installation](../README.md#installation).
Training and inference use the same frozen uv environment.

## Data

Training consumes native Rot6D20 LeRobot v3 data. Each state/action row contains
left position (3), left rotation (6), left gripper (1), right position (3),
right rotation (6), and right gripper (1). The rotation convention is the first
two matrix columns concatenated column by column. XYZ uses shared mixture
min/max statistics, rotations remain native, and grippers use binary targets.
Keep the three views in the native loader and inference order: head, left wrist,
right wrist (`cam_high`, `cam_left_wrist`, `cam_right_wrist`).
The model uses one current observation, 32 actions and 32 future frames/states.

Provide `clean_data_root_dir` and `enhanced_data_root_dir`. The `robotwin` data
entry covers 50 tasks and samples uniformly over all indexed training chunks.
Dataset paths are defined in `starVLA/dataloader/robotwin.py`.
Each referenced LeRobot source needs `meta/` metadata, `data/` parquet files and
`videos/` camera files with paths matching its metadata.
Training stores step-index caches as JSON under the run's `cache/steps/` directory.
Pickle step caches supplied with datasets are ignored.

The supplied `worldsync_sim.yaml` uses this entry with AFE and IE enabled.
Regenerate normalization statistics, the pair audit and AFE target statistics
whenever the training data changes.

Provide your own training data and intervention annotations. The preparation
tool converts existing pair manifests and does not discover new pairs.

## Local Config

```bash
cp examples/robotwin/train_files/worldsync_sim.yaml worldsync.local.yaml
```

Edit all `/path/to/` locations in the local file, including `wan_checkpoint`,
dataset roots, `intervention_pair_manifest`, `action_forcing_target_stats_path`
and `run_root_dir`. Paths resolve from the working directory. Keep run IDs unique.

For the official initialization, keep `framework.wan_backbone_init: official`.
For robot pretraining, use `robot_pretrained` and set `wan_robot_checkpoint` to
the validated robot DiT weights. The official Wan directory is required in both
cases for architecture, VAE and T5. Only the DiT initialization changes.
Download the approximately 10 GB [robot DiT checkpoint](https://huggingface.co/XuWuLingYu/Wan2.2-5B-Robot/resolve/f77238b15930025bd64207bad5e3eb0cee28c582/checkpoint.safetensors)
yourself into `pretrained/Wan2.2-5B-Robot/checkpoint.safetensors`, then set
`framework.wan_robot_checkpoint` to that local path. The model loads local
weights directly.

## Intervention Pairs

Use an existing manifest with matched observable context and distinct action
sequences. To convert supported historical AEFM v1 row names:

```bash
uv run --frozen python examples/robotwin/train_files/prepare_intervention_manifest.py \
  --source /your/data/source_pairs.jsonl --output /your/data/intervention_pairs.jsonl
```

Both historical AEFM v1 and `wanworld_intervention_pair_group_v1` are supported.
Pair paths and episode IDs must match the training data. Set
`context_assurance: observable_strict_v1` only after verifying matched observations.

Export normalization statistics from the configured training mixture:

```bash
uv run --frozen python examples/robotwin/train_files/preflight_worldsync.py \
  --config worldsync.local.yaml --check-data \
  --statistics-output /your/data/dataset_statistics.json
```

The statistics output must not already exist. Make a text file with one selected
task name per line, then audit the manifest using these mixture statistics:

```bash
uv run --frozen python examples/robotwin/train_files/audit_intervention_manifest.py \
  --manifest /your/data/intervention_pairs.jsonl \
  --data-root /your/data/enhanced_lerobot \
  --dataset-statistics /your/data/dataset_statistics.json \
  --tasks-file /your/data/tasks.txt --workers 16
```

The audit checks Rot6D conventions and normalized action/state differences.
`--data-root` must resolve every pair member's path. Keep the generated
`.audit.json` with the manifest. To combine manifests, pass repeated `--source`
arguments to `combine_intervention_manifests.py`, then audit the combined result.

## AFE Statistics

The formal AFE configuration uses eight blocks tapped at layers 8-22, slot reads,
learnable per-step queries, and initial-relative displacement targets (`disp`).
Its loss weight is 0.02. IE uses weight 0.1 and paired-batch fraction 0.25.
Compute target statistics once from the selected mixture, using the same seed
as training (45 in the supplied config):

```bash
uv run --frozen python examples/robotwin/train_files/compute_afe_target_stats.py \
  --config worldsync.local.yaml \
  --seed 45 --num-samples 8192 --output /your/data/afe_target_stats.json
```

Set `action_forcing_target_stats_path`
to this output. Use a new output path and keep the statistics with the run.

## Launch

```bash
uv run --frozen accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero3_bf16_wanworld_k32.yaml \
  --num_processes 8 starVLA/training/train_starvla.py \
  --config_yaml worldsync.local.yaml
```

The launcher uses one node, eight GPUs, ZeRO-3, BF16, batch size 2 per device
and accumulation 1. Save recipe changes in the local YAML and rerun preflight.
For optional logging and text-cache settings, copy `.env.example` to `.env`,
edit it and source it. Use `trackers: [jsonl]` for local logging.

## Inference

Use [Weights and Examples](release.md) for the released checkpoint and two
examples. For your own LeRobot trajectories, use the replay command below.

Keep `config.yaml` and `dataset_statistics.json` at the run root, alongside
`checkpoints/steps_<N>_model.safetensors` or `final_model/model.safetensors`.
Checkpoints are model-only snapshots, not full optimizer/scheduler resumes.
Move the complete run directory together, and update external Wan/resource
paths in the config if they changed. AFE target statistics must remain available
at the configured path when reconstructing a checkpoint that enables AFE.

```bash
uv run --frozen python examples/robotwin/eval_files/wm_autoregressive_replay.py \
  --ckpt /your/run/final_model/model.safetensors --task place_burger_fries \
  --data-root-dir /your/data/clean_lerobot --output-dir outputs/worldsync_replay
```

`--data-root-dir` overrides the saved data roots, including the clean LeRobot
root read by replay. Explicit `--clean-data-root-dir` or
`--enhanced-data-root-dir` flags take precedence for their respective roots.

Replay normalizes raw actions and states using the checkpoint's
`dataset_statistics.json` at the run root, with the same transforms as training.
Keep this file with the checkpoint. Do not replace it with single-task dataset
statistics. Missing or incompatible statistics stop replay before inference.

Score generated videos in the separate [WorldEcho environment](release.md#scoring).
