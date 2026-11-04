"""Small public pipelines. Private datasets and scheduling stay outside this package."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

from worldecho.io import (
    load_request,
    read_chunks,
    read_predictions,
    read_rows,
    read_settings,
    write_jsonl,
)
from worldecho.records import MetricRecord, PredictionRecord


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _start(output: str | Path) -> Path:
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    _json(root / "status.json", {"status": "running", "complete": False})
    return root


@contextmanager
def _run(output):
    root = _start(output)
    completed = False
    try:
        yield root
        completed = True
    finally:
        if not completed:
            _json(root / "status.json", {"status": "failed", "complete": False})


def evaluate(manifest: str, predictions: str, config: str, output: str) -> None:
    from omegaconf import OmegaConf
    from worldecho.evaluation.visual_gate import VISUAL_GATE_CHECK_NAMES
    from worldecho.evaluation.aggregate import summarize_paper
    from worldecho._video import probe_video
    from worldecho.models.base import validate_frame_count

    chunks, videos = read_chunks(manifest), read_predictions(predictions)
    ids = {chunk.chunk_id for chunk in chunks}
    if ids != {video.chunk_id for video in videos} or len({video.wm_name for video in videos}) != 1:
        raise ValueError("one model and exactly matching query/prediction IDs are required")
    if any(not chunk.task.strip() for chunk in chunks):
        raise ValueError("every query requires a task for task-macro aggregation")
    for video in videos:
        if not Path(video.video_path).is_file() or Path(video.video_path).stat().st_size == 0:
            raise FileNotFoundError(video.video_path)
        if "includes_initial_frame" in video.metadata and type(video.metadata["includes_initial_frame"]) is not bool:
            raise ValueError(f"includes_initial_frame must be boolean: {video.chunk_id}")
        validate_frame_count(
            probe_video(video.video_path).frames,
            video.metadata.get("includes_initial_frame"),
        )
    settings = read_settings(config)
    cfg = OmegaConf.create(settings)
    gate = cfg.visual_gate
    if gate.enabled is not True or gate.short_circuit is not False:
        raise ValueError("evaluate requires all four gates without short-circuiting")
    for name in VISUAL_GATE_CHECK_NAMES:
        if gate[name].enabled is not True:
            raise ValueError(f"evaluate requires enabled {name}")
    if cfg.trajectory_alignment.extraction.max_frames is not None:
        raise ValueError("full evaluation cannot truncate trajectory extraction frames")
    if cfg.trajectory_alignment.save_artifacts_dir is not None:
        raise ValueError("save_artifacts_dir is managed inside the new output directory")
    with _run(output) as root:
        # Runtime evidence is saved with outputs, never added to the distributed source.
        config_snapshot = root / "scoring_config.json"
        _json(config_snapshot, settings)
        # Third-party evaluators may intentionally change process-wide AMP or
        # CUDA backends. Fresh subprocesses preserve each component's own policy.
        import subprocess
        import sys

        seed = int(settings.get("evaluation_seed", 42))
        stages = {}
        for name in (*VISUAL_GATE_CHECK_NAMES, "trajectory"):
            stage_path = root / "stages" / f"{name}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worldecho.evaluation.worker",
                    "--stage",
                    name,
                    "--manifest",
                    str(Path(manifest).resolve()),
                    "--predictions",
                    str(Path(predictions).resolve()),
                    "--config",
                    str(config_snapshot),
                    "--output",
                    str(stage_path),
                    "--artifacts",
                    str(root / "trajectories"),
                    "--seed",
                    str(seed),
                ],
                check=True,
            )
            evidence = json.loads(stage_path.read_text(encoding="utf-8"))
            rows = evidence["results"]
            if evidence["stage"] != name or evidence["seed"] != seed:
                raise ValueError("worker stage or seed mismatch")
            if len(rows) != len(chunks) or {r["chunk_id"] for r in rows} != ids:
                raise ValueError("worker results must contain every query exactly once")
            stages[name] = {r["chunk_id"]: r["result"] for r in rows}
        by_id = {video.chunk_id: video for video in videos}
        metrics = []
        for chunk in chunks:
            prediction = by_id[chunk.chunk_id]
            checks = {name: stages[name][chunk.chunk_id] for name in VISUAL_GATE_CHECK_NAMES}
            passed = all(check["passed"] for check in checks.values())
            gate_metrics = {
                "enabled": True,
                "passed": passed,
                "short_circuit": False,
                "chunk_id": chunk.chunk_id,
                "video_path": prediction.video_path,
                "checks": checks,
            }
            trajectory = stages["trajectory"][chunk.chunk_id]
            metrics.append(
                MetricRecord(
                    chunk.chunk_id,
                    prediction.wm_name,
                    passed,
                    trajectory["score"],
                    {"visual_gate": gate_metrics, "trajectory_alignment": trajectory},
                )
            )
        # Validate complete results before publishing metrics and a final summary.
        summary = summarize_paper(chunks, metrics)
        write_jsonl(root / "metrics.jsonl", metrics)
        summary["scoring_config"] = "scoring_config.json"
        _json(root / "summary.json", summary)
        _json(
            root / "status.json", {"status": "complete", "complete": True, "queries": len(metrics)}
        )


def _write_lossless(path: Path, frames, fps: float) -> None:
    import subprocess

    height, width = frames.shape[1:3]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )


def generate(manifest: str, model_config: str, output: str) -> None:
    from worldecho.models.base import load_adapter, validate_video

    rows = read_rows(manifest)
    settings = read_settings(model_config)
    with _run(output) as root:
        model = load_adapter(settings)
        predictions = []
        for index, row in enumerate(rows):
            request = load_request(row, Path(manifest).resolve().parent)
            video = model.generate(request)
            fps = validate_video(video, request)
            filename = f"video_{index:06d}.mkv"
            _write_lossless(root / filename, video.frames, fps)
            predictions.append(
                PredictionRecord(
                    row["chunk_id"],
                    settings["name"],
                    filename,
                    {
                        "frame_timestamps": [float(t) for t in video.frame_timestamps],
                        "includes_initial_frame": video.includes_initial_frame,
                        "seed": request.seed,
                        "format": "lossless_ffv1",
                    },
                )
            )
        write_jsonl(root / "predictions.jsonl", predictions)
        _json(
            root / "generation.json",
            {
                "model": settings["name"],
                "adapter": settings["adapter"],
                "purpose": "model generation; no quality score",
            },
        )
        _json(root / "status.json", {"status": "complete", "complete": True, "queries": len(rows)})


def check_model(model_config: str, sample: str) -> None:
    from worldecho.models.base import load_adapter, validate_video

    path = Path(sample).resolve()
    request = load_request(json.loads(path.read_text()), path.parent)
    model = load_adapter(read_settings(model_config))
    video = model.generate(request)
    fps = validate_video(video, request)
    print(
        json.dumps(
            {
                "interface_check": "passed",
                "quality_evaluation": "not_run",
                "frames": len(video.frames),
                "fps": fps,
                "includes_initial_frame": video.includes_initial_frame,
            }
        )
    )
