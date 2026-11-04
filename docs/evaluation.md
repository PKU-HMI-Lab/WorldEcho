# Evaluation

WorldEcho scores saved predictions with four visual gates and pose-aware NDTW.
For installation and runnable examples, start with [Weights and Examples](release.md).

## Inputs

Provide a query manifest and predictions as JSONL. Paths are relative to their
manifest file. Query IDs must be unique and match across both files.
Score one model at a time. Every query needs a task for task-macro aggregation.

Example query using an HDF5 camera:

```json
{"chunk_id":"case","task":"task-name","gt":{"type":"hdf5_camera","path":"gt.hdf5","camera_key":"observation/head_camera/rgb","start_frame":0,"frames":33,"width":320,"height":256,"fps":30,"color_mode":"rgb_no_swap"}}
```

For a video file, use `type: video`, `path`, `start_frame`, `frames`, `width`,
`height`, `fps` and `preserve_frames: true`. Existing ChunkRecord manifests
remain supported. HDF5 images require an explicit `color_mode`, with no automatic
default. Use `rgb_no_swap` for legacy RoboTwin
RGB-in-OpenCV-order sources and `bgr_to_rgb` for conventionally encoded images.

Example prediction:

```json
{"chunk_id":"case","wm_name":"my-model","video_path":"rollout.mkv","metadata":{"includes_initial_frame":true}}
```

Predictions must decode to 32 future frames, or 33 frames including the initial
observation. Set `metadata.includes_initial_frame` to `false` or `true` accordingly.
Older manifests without this field remain accepted at 32 or 33 frames. The evaluator
checks decoded counts before starting GPU scoring. The EEF tracking threshold stays
at 16 qualifying frames.

## Configuration

`configs/evaluation.yaml` points to the [documented resources](release.md).
For your own data, copy it within `configs/` and update the resource paths and
query-ID-keyed first-frame masks. Paths resolve relative to the config file.
Absolute paths and explicit environment interpolation are supported.

AnyPos uses `anypos_source: builtin:anypos`. Its inference code is bundled.
SAM3 must be installed from `third_party/sam3` and use that same source path
in the config. GT and masks are evaluator inputs, never generation inputs.

## Metrics

| Component | Setting |
|---|---|
| Image quality | MUSIQ SPAQ, threshold 0.33 |
| Motion smoothness | VFIMamba, threshold 0.45 |
| End-effector visibility | SAM3 mask tracking T8/N16 OR text detection with stride 2 |
| Arm integrity | Qwen3-VL-8B-Instruct |
| Trajectory alignment | AnyPos poses, FastDTW, rotation weight 0.05 metres/radian |

All four gates run for every query. AnyPos also processes visually invalid videos.
Raw NDTW averages pose costs over each valid arm's alignment path, then across arms.
Integrity-gated error uses raw NDTW for passing videos and exactly 0.3 for visual
failures. Passing errors are not clipped. Both errors are averaged within tasks,
then equally across tasks. Visual pass rate is the fraction of passing queries.
Lower errors and higher pass rates are better.

Fully static clips retain the motion gate's recorded static-pair exception.
Missing models, insufficient frames, disabled checks and nonfinite scores do not
count as completed evaluation. Keep the supplied versions and thresholds for
comparable results. PSNR, SSIM, LPIPS and FVD are outside this evaluation core.

## Outputs

Use a new `--output` directory. Existing runs are not overwritten or resumed.
The four gates and AnyPos run sequentially in five separate processes using
one resolved config snapshot and `evaluation_seed` (default 42).

| Output | Contents |
|---|---|
| `metrics.jsonl` | Per-query `raw_pose_ndtw` and details in `metrics.trajectory_alignment` |
| `summary.json` | Task-macro errors, visual pass rate and the path to the scoring config |
| `scoring_config.json` | Resolved config used by all workers |
| `trajectories/`, `stages/` | Extracted trajectories and stage results |
| `status.json` | `complete: true` only after successful evaluation |

The config section is `trajectory_alignment`. Historical
`ee_trajectory_accuracy` configs and result files remain readable.
Failed runs retain diagnostics with `complete: false`.

## Resources

Use the [scoring environment](../environments/scoring/README.md) with
`ffmpeg` and `ffprobe`. Download the versions listed in
[Weights and Examples](release.md) to the configured paths.

The full benchmark and annotations remain private. Use the two
[release examples](release.md) or your own data for local evaluation.
