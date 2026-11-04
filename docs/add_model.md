# Model Integration

> [!IMPORTANT]
> **We welcome model integrations through pull requests.** We run official tests
> with a shared evaluation protocol and publish aggregate leaderboard results.
> **The full test set and annotations remain private at this stage** to help
> maintain fair comparisons and prevent test data from being used for training.
> The two release examples are only for integration and workflow checks.

Implement `load(config, device)` and `generate(GenerationRequest) -> GeneratedVideo`
using the [adapter template](../examples/adapter_template.py). Use a no-argument
constructor and load weights once. Install the adapter and its model dependencies
in the model environment, separate from WorldEcho scoring.

```yaml
name: my-model
adapter: my_package.adapter:MyACWM
device: cuda
config:
  checkpoint: /your/model/path
```

Put heavyweight imports inside `load` or `generate`. Use absolute paths or
OmegaConf environment interpolation for model assets. Keep model dependencies
out of WorldEcho's base requirements and leave the evaluator unchanged.

## Inputs

A generation manifest is JSONL. A `check-model` sample is one JSON object in the
same format. Paths are relative to the manifest or sample file.

```json
{"chunk_id":"example","initial_images":{"cam_high":"head.npy","cam_left_wrist":"left.npy","cam_right_wrist":"right.npy"},"actions":"actions.npy","action_fps":30,"instruction":"","initial_state":null,"seed":0}
```

- **Images**: uint8 RGB arrays in height/width/channel order, or PNG/JPEG files.
  Reject missing required camera views.
- **Actions**: finite, unnormalized floating-point arrays with shape `(32, 20)`.
  Each arm uses translation increments in metres in the robot base frame (3),
  relative rotation (6) and next-step gripper opening (1). Left arm comes first.
  Rotation uses the first two matrix columns concatenated columnwise and maps
  the earlier pose to the later pose in the base frame. Grippers use 0 closed, 1 open.
- **Action rate**: `action_fps` defines uniform intervals from the initial observation.
  The adapter handles camera layout, native action conversion and normalization
  using the checkpoint's training statistics.
- **Initial state**: null or a finite 20D NumPy vector with absolute positions,
  first-two-column rotations and current gripper openings. Reject null if required.
- **Instruction and seed**: text (possibly empty) and a nonnegative integer.

Only the documented keys are accepted. Models receive arrays, not the evaluation
manifest. GT, future states, masks and calibration are not model inputs.
The adapter API does not restrict filesystem or network access.

## Outputs

Return head-camera RGB as a uint8 array in time/height/width/channel order, one
timestamp in seconds per frame and `includes_initial_frame`. Timestamps must be
finite, strictly increasing and uniformly spaced. Use timestamp zero for an
included initial frame, otherwise start after zero. Cover the full action duration
without silently padding or interpolating frames.
Return exactly 32 future frames, or 33 frames including the initial observation.
Each future frame timestamp must match its action step.

Generation writes lossless FFV1 MKV videos and `predictions.jsonl`, preserving
timestamps, seed and the initial-frame flag.

## Interface Check

For an adapter installed in the scoring environment, run from the WorldEcho root.
Models with separate dependencies should use their own uv project.

```bash
uv run --frozen --project environments/scoring python examples/make_model_input.py /tmp/interface-sample
uv run --frozen --project environments/scoring worldecho check-model --model configs/my-model.local.yaml \
  --sample /tmp/interface-sample/sample.json
uv run --frozen --project environments/scoring worldecho generate --manifest /tmp/interface-sample/manifest.jsonl \
  --model configs/my-model.local.yaml --output runs/predictions
```

These synthetic inputs test the interface, not benchmark performance.

## WorldSync

The [WorldSync adapter](../worldecho/models/worldsync.py) uses strict checkpoint
loading. Keep `config.yaml`, `dataset_statistics.json` and required AFE statistics
with `checkpoints/steps_<N>_model.safetensors` or `final_model/model.safetensors`.
Use head, left wrist, right wrist camera order and `cam_high` output. The adapter
expects 32 actions and 33 output frames and preserves training normalization.
See [Weights and Examples](release.md) for setup and inference.

## Pull Requests

Include the adapter, inference config, weight/version reference, license,
installation steps, hardware requirements and a successful `check-model` result.
Do not commit model weights, private data or run outputs. Maintainers review the
integration, evaluate it on the private test set and publish aggregate leaderboard
results. Submitting a PR does not automatically update the leaderboard.

## Official Runs

Treat submitted adapters and model images as untrusted code. Run generation on
an isolated worker without private datasets or credentials. Disable networking,
run as a non-root user, and mount only reviewed generation inputs and model
weights read-only, plus an empty output directory. Do not mount GT, masks,
calibration, host home directories or the Docker socket. A separate uv
environment alone does not provide this isolation.

Install dependencies and download weights before isolation. Review the output
videos and prediction manifest, then score them in a separate trusted environment.
Only reviewed aggregate results may be published. These are operator requirements,
not protections implemented by `worldecho generate`.
