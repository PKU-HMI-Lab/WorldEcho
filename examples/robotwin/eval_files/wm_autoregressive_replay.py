#!/usr/bin/env python3
"""Autoregressive WorldSync world-model replay on one clean expert trajectory.

The script samples windows from a clean ActionFollowingData trajectory, feeds
the first real observation and the first action chunk into WorldSync WM inference,
then rolls forward by using the generated video's last frame as the next
conditioning observation.  This isolates the generation branch without the
RobotWin simulator or the action-prediction server path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT_ROOT = "outputs/worldsync_replay"


def resolve_run_dir(ckpt_path: Path) -> Path:
    parent = ckpt_path.parent
    if parent.name in {"checkpoints", "final_model"}:
        return parent.parent
    return parent


def default_config_path(ckpt_path: Path) -> Path:
    run_dir = resolve_run_dir(ckpt_path)
    for name in ("config.full.yaml", "config.yaml"):
        path = run_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No config.full.yaml/config.yaml found under {run_dir}")


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def load_eval_data_cfg(ckpt_path: Path, config_yaml: str | None):
    cfg_path = Path(config_yaml) if config_yaml else default_config_path(ckpt_path)
    cfg = OmegaConf.load(str(cfg_path))
    data_cfg = cfg.datasets.vla_data
    am = cfg.framework.action_model
    extra = OmegaConf.create(
        {
            "past_action_window_size": int(am.past_action_window_size),
            "future_action_window_size": int(am.future_action_window_size),
            "action_dim": int(cfg.framework.action_dim),
        }
    )
    return cfg, cfg_path, OmegaConf.merge(data_cfg, extra)


def resolve_local_root(path: str | Path, *, explicit: str | None = None) -> Path:
    """Use an explicit local root or the existing path saved during training."""
    if explicit:
        resolved = Path(explicit).expanduser()
        if not resolved.is_dir():
            raise FileNotFoundError(f"explicit data root does not exist: {resolved}")
        return resolved

    original = Path(str(path)).expanduser()
    if original.is_dir():
        return original

    raise FileNotFoundError(f"data root does not exist: {original}; set --data-root-dir to its local location")


def patch_data_roots(
    data_cfg: Any,
    *,
    clean_data_root_dir: str | None = None,
    enhanced_data_root_dir: str | None = None,
    data_root_dir: str | None = None,
) -> Any:
    """Override saved data roots; explicit per-root flags take precedence."""
    clean_root = resolve_local_root(
        cfg_get(data_cfg, "clean_data_root_dir", ""),
        explicit=clean_data_root_dir or data_root_dir,
    )
    enhanced_root = resolve_local_root(
        cfg_get(data_cfg, "enhanced_data_root_dir", cfg_get(data_cfg, "data_root_dir", "")),
        explicit=enhanced_data_root_dir or data_root_dir,
    )
    updates = {
        "clean_data_root_dir": str(clean_root),
        "enhanced_data_root_dir": str(enhanced_root),
    }
    if data_root_dir is not None:
        updates["data_root_dir"] = str(resolve_local_root("", explicit=data_root_dir))
    return OmegaConf.merge(data_cfg, OmegaConf.create(updates))


def default_data_rel(task: str) -> str:
    return f"demo_clean_zed2i_visible/{task}"


def set_checkpoint_statistics(dataset: Any, statistics: dict[str, Any]) -> None:
    """Use the training mixture's statistics before transforming raw samples."""
    from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata

    metadata = dataset.metadata.model_dump(mode="json")
    tag = dataset.metadata.embodiment_tag.value
    if tag not in statistics:
        raise ValueError(f"Checkpoint statistics missing embodiment {tag!r}")
    saved = statistics[tag]
    modes = {
        key: mode
        for transform in dataset.transforms.transforms
        for key, mode in getattr(transform, "normalization_modes", {}).items()
    }
    for modality in ("action", "state"):
        keys = dataset.modality_keys[modality]
        widths = [len(metadata["statistics"][modality][key.split(".", 1)[1]]["mean"]) for key in keys]
        dimension = sum(widths)
        values = saved.get(modality, {})
        for name in ("min", "max", "mean", "std", "q01", "q99"):
            array = np.asarray(values.get(name, []), dtype=np.float64)
            if array.shape != (dimension,) or not np.isfinite(array).all():
                raise ValueError(f"Checkpoint {modality}.{name} must contain {dimension} finite values")
        if modality == "action":
            expected_modes = [modes.get(key, "none") for key, width in zip(keys, widths) for _ in range(width)]
            if values.get("normalization_modes") != expected_modes:
                raise ValueError("Checkpoint action normalization modes do not match the replay data config")
        offset = 0
        for key, width in zip(keys, widths):
            metadata["statistics"][modality][key.split(".", 1)[1]] = {
                name: values[name][offset : offset + width] for name in ("min", "max", "mean", "std", "q01", "q99")
            }
            offset += width
    dataset.set_transforms_metadata(DatasetMetadata.model_validate(metadata))


def build_single_dataset(*, data_cfg: Any, data_rel: str, task: str, ckpt_path: Path):
    from starVLA.dataloader.actionfollowing_datasets import ActionFollowingSingleDataset, _DatasetSpec

    statistics_path = resolve_run_dir(ckpt_path) / "dataset_statistics.json"
    if not statistics_path.is_file():
        raise FileNotFoundError(f"Replay requires the checkpoint's training statistics: {statistics_path}")
    statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
    clean_root = Path(str(cfg_get(data_cfg, "clean_data_root_dir", "")))
    enhanced_root = Path(str(cfg_get(data_cfg, "enhanced_data_root_dir", cfg_get(data_cfg, "data_root_dir", ""))))
    if not clean_root.is_dir():
        raise FileNotFoundError(f"clean_data_root_dir missing: {clean_root}")
    if not enhanced_root.is_dir():
        raise FileNotFoundError(f"enhanced_data_root_dir missing: {enhanced_root}")
    spec = _DatasetSpec(
        kind="clean_lerobot",
        rel_path=data_rel,
        task=task,
        value_gt=1.0,
    )
    dataset = ActionFollowingSingleDataset(
        spec,
        clean_root=clean_root,
        enhanced_root=enhanced_root,
        data_cfg=data_cfg,
    )
    set_checkpoint_statistics(dataset.lerobot_dataset, statistics)
    return dataset


def lightweight_clean_samples(*, data_cfg: Any, data_rel: str) -> list[dict[str, Any]]:
    clean_root = Path(str(cfg_get(data_cfg, "clean_data_root_dir", "")))
    dataset_dir = clean_root / data_rel
    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no LeRobot parquet under {dataset_dir / 'data'}")

    frames = [pd.read_parquet(path, columns=["episode_index"]) for path in parquet_files]
    df = pd.concat(frames, ignore_index=True)
    samples: list[dict[str, Any]] = []
    for episode_index, group in df.groupby("episode_index", sort=True):
        source_length = int(len(group))
        if source_length <= 0:
            continue
        # Keep partial tail chunks so autoregressive replay reaches trajectory end.
        max_start = max(source_length - 1, 0)
        for start in range(max_start + 1):
            samples.append(
                {
                    "path": str(dataset_dir),
                    "source_id": f"{dataset_dir}::episode:{int(episode_index)}",
                    "family": "clean",
                    "unit_level": "trajectory",
                    "start": int(start),
                    "source_length": source_length,
                    "frame_length": source_length,
                    "length": int(source_length - start),
                }
            )
    if not samples:
        raise RuntimeError(f"no clean samples indexed under {dataset_dir}")
    return samples


def select_trajectory_records(
    samples: list[dict[str, Any]],
    trajectory_index: int,
    query_stride: int,
    max_chunks: int | None,
) -> tuple[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample.get("source_id", sample.get("path", "")))].append(sample)
    if not grouped:
        raise RuntimeError("No trajectories found in selected dataset")
    for records in grouped.values():
        records.sort(key=lambda sample: int(sample.get("start", 0)))
    source_ids = sorted(grouped)
    if trajectory_index < 0 or trajectory_index >= len(source_ids):
        raise IndexError(f"trajectory_index={trajectory_index} outside [0, {len(source_ids) - 1}]")
    source_id = source_ids[trajectory_index]
    records = grouped[source_id]
    first_start = int(records[0].get("start", 0))
    selected = [sample for sample in records if (int(sample.get("start", 0)) - first_start) % query_stride == 0]
    if max_chunks is not None:
        selected = selected[:max_chunks]
    return source_id, selected or [records[0]]


def write_selected_records_metadata(
    path: Path,
    *,
    source_id: str,
    records: list[dict[str, Any]],
    data_rel: str,
    config_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "data_rel": data_rel,
                "config": str(config_path),
                "source_id": source_id,
                "num_selected_chunks": len(records),
                "selected": [
                    {
                        "sample_index": idx,
                        "start": int(sample.get("start", 0)),
                        "length": int(sample.get("length", 0)),
                        "source_length": int(sample.get("source_length", 0)),
                        "frame_length": int(sample.get("frame_length", 0)),
                        "unit_level": str(sample.get("unit_level", "")),
                        "family": str(sample.get("family", "")),
                        "path": str(sample.get("path", "")),
                    }
                    for idx, sample in enumerate(records)
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def sample_source_key(sample: dict[str, Any], fallback: int | str) -> str:
    for key in ("source_id", "path"):
        value = sample.get(key)
        if value not in (None, ""):
            return str(value)
    for key in ("trajectory_id", "episode_index", "episode_id"):
        value = sample.get(key)
        if value not in (None, ""):
            return f"{key}:{value}"
    return str(fallback)


def group_samples_by_source(dataset: Any) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(dataset.samples):
        grouped[sample_source_key(sample, idx)].append(idx)
    for indices in grouped.values():
        indices.sort(key=lambda i: int(dataset.samples[i].get("start", 0)))
    return dict(sorted(grouped.items(), key=lambda item: item[0]))


def select_trajectory_indices(
    dataset: Any,
    trajectory_index: int,
    query_stride: int,
    max_chunks: int | None,
) -> tuple[str, list[int]]:
    grouped = group_samples_by_source(dataset)
    if not grouped:
        raise RuntimeError("No trajectories found in selected dataset")
    source_ids = list(grouped)
    if trajectory_index < 0 or trajectory_index >= len(source_ids):
        raise IndexError(f"trajectory_index={trajectory_index} outside [0, {len(source_ids) - 1}]")

    source_id = source_ids[trajectory_index]
    all_indices = grouped[source_id]
    by_start = {int(dataset.samples[i].get("start", 0)): i for i in all_indices}
    starts = sorted(by_start)
    selected: list[int] = []
    first_start = starts[0]
    for start in starts:
        if (start - first_start) % query_stride == 0:
            selected.append(by_start[start])
            if max_chunks is not None and len(selected) >= max_chunks:
                break
    return source_id, selected or [all_indices[0]]


def select_trajectory_samples(
    dataset: Any,
    trajectory_index: int,
    query_stride: int,
    max_chunks: int | None,
    action_chunk_size: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Select every autoregressive chunk in one source trajectory.

    Some dataset backends expose every stride-1 window in ``dataset.samples``;
    others only expose one trajectory-level record and expand inside
    ``__getitem__``.  WM replay needs source-level chunks at stride 32, so build
    the requested start list from ``source_length`` and synthesize missing
    sample records when the backend has not materialized them.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, sample in enumerate(dataset.samples):
        record = dict(sample)
        record["_sample_index"] = int(idx)
        grouped[sample_source_key(sample, idx)].append(record)
    if not grouped:
        raise RuntimeError("No trajectories found in selected dataset")

    for records in grouped.values():
        records.sort(key=lambda sample: int(sample.get("start", 0)))
    source_ids = list(sorted(grouped))
    if trajectory_index < 0 or trajectory_index >= len(source_ids):
        raise IndexError(f"trajectory_index={trajectory_index} outside [0, {len(source_ids) - 1}]")

    source_id = source_ids[trajectory_index]
    records = grouped[source_id]
    first = dict(records[0])
    first_start = int(first.get("start", 0))
    source_length = int(first.get("source_length", first.get("frame_length", first.get("length", action_chunk_size))))
    # Include partial tail chunks and let the dataset padding logic repeat/pad
    # the final action/frame as needed.  This makes "full trajectory" mean no
    # silent truncation to the last complete 32-step chunk.
    max_start = max(first_start, source_length - 1)
    starts = list(range(first_start, max_start + 1, int(query_stride)))
    if not starts:
        starts = [first_start]
    if max_chunks is not None:
        starts = starts[:max_chunks]

    by_start = {int(sample.get("start", 0)): sample for sample in records}
    selected: list[dict[str, Any]] = []
    for start in starts:
        sample = dict(by_start.get(start, first))
        start_delta = int(start) - int(sample.get("start", first_start))
        sample["start"] = int(start)
        sample["source_length"] = int(source_length)
        sample["frame_length"] = int(sample.get("frame_length", source_length))
        sample["length"] = max(1, int(sample["frame_length"]) - int(start))
        if "base_index" in sample and start_delta != 0:
            sample["base_index"] = int(sample.get("base_index", 0)) + int(start_delta)
        selected.append(sample)
    return source_id, selected


def dataset_item_from_sample(dataset: Any, sample: dict[str, Any]) -> dict[str, Any]:
    """Materialize one sample dict through the dataset's normal item path."""
    if getattr(dataset, "lerobot_dataset", None) is not None:
        return dataset._get_lerobot_item(sample)
    original_samples = dataset.samples
    try:
        dataset.samples = [sample]
        return dataset[0]
    finally:
        dataset.samples = original_samples


def filter_complete_chunk_records(
    records: list[dict[str, Any]],
    *,
    future_horizon: int,
    include_padded_tail: bool,
) -> tuple[list[dict[str, Any]], list[int]]:
    if include_padded_tail:
        return records, []
    required_length = int(future_horizon) + 1
    complete = []
    skipped_starts = []
    for record in records:
        remaining = int(
            record.get(
                "length",
                int(record.get("source_length", required_length)) - int(record.get("start", 0)),
            )
        )
        if remaining >= required_length:
            complete.append(record)
        else:
            skipped_starts.append(int(record.get("start", 0)))
    return complete, skipped_starts


def to_numpy_image(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def save_observation_strip(path: Path, samples: list[dict[str, Any]], starts: list[int]) -> None:
    if not samples:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_frames = min(len(samples), 12)
    view_count = len(samples[0]["image"])
    fig, axes = plt.subplots(view_count, max_frames, figsize=(max_frames * 2.2, view_count * 2.2))
    axes = np.asarray(axes).reshape(view_count, max_frames)
    for col in range(max_frames):
        for row in range(view_count):
            axes[row, col].imshow(to_numpy_image(samples[col]["image"][row]))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(f"step {starts[col]}", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_selected_trajectory_metadata(
    path: Path,
    *,
    dataset: Any,
    source_id: str,
    selected_indices: list[int],
    data_rel: str,
    config_path: Path,
) -> None:
    records = []
    for idx in selected_indices:
        sample = dataset.samples[idx]
        records.append(
            {
                "sample_index": int(idx),
                "start": int(sample.get("start", 0)),
                "length": int(sample.get("length", 0)),
                "source_length": int(sample.get("source_length", 0)),
                "frame_length": int(sample.get("frame_length", 0)),
                "unit_level": str(sample.get("unit_level", "")),
                "family": str(sample.get("family", "")),
                "path": str(sample.get("path", "")),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "data_rel": data_rel,
                "config": str(config_path),
                "source_id": source_id,
                "num_selected_chunks": len(selected_indices),
                "selected": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_selected_sample_metadata(
    path: Path,
    *,
    source_id: str,
    selected_samples: list[dict[str, Any]],
    data_rel: str,
    config_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, sample in enumerate(selected_samples):
        records.append(
            {
                "sample_index": int(sample.get("_sample_index", idx)),
                "start": int(sample.get("start", 0)),
                "length": int(sample.get("length", 0)),
                "source_length": int(sample.get("source_length", 0)),
                "frame_length": int(sample.get("frame_length", 0)),
                "unit_level": str(sample.get("unit_level", "")),
                "family": str(sample.get("family", "")),
                "path": str(sample.get("path", "")),
            }
        )
    path.write_text(
        json.dumps(
            {
                "data_rel": data_rel,
                "config": str(config_path),
                "source_id": source_id,
                "num_selected_chunks": len(selected_samples),
                "selected": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="WorldSync checkpoint path")
    parser.add_argument("--config-yaml", default=None, help="Defaults to run config.full.yaml/config.yaml")
    parser.add_argument("--task", default="place_burger_fries")
    parser.add_argument("--data-rel", default=None, help="Defaults to clean expert task rel path")
    parser.add_argument("--clean-data-root-dir", default=None, help="Override clean LeRobot root")
    parser.add_argument("--enhanced-data-root-dir", default=None, help="Override enhanced canonical root")
    parser.add_argument(
        "--data-root-dir", default=None, help="Override replay data roots; per-root flags take precedence"
    )
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional cap on autoregressive chunks. Default: replay all available chunks in the selected trajectory.",
    )
    parser.add_argument("--query-stride", type=int, default=None, help="Default: action chunk size")
    parser.add_argument("--num-steps", type=int, default=20, help="WorldSync WM denoise steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--text-embedding-cache-path", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Index trajectory and write metadata only")
    parser.add_argument(
        "--include-padded-tail",
        action="store_true",
        help="Include a final chunk without 32 real future frames. Default: exclude it from quality evaluation.",
    )
    return parser


def image_to_uint8(image: Any) -> np.ndarray:
    return to_numpy_image(image)


def resize_to(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    import cv2

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def split_generated_last_views(model: Any, sample_video: np.ndarray) -> list[np.ndarray]:
    """Return per-view last-frame RGB images from one decoded WorldSync video sample."""
    mode = str(getattr(model, "gen_multiview_mode", "primary"))
    if mode == "view_dependent_3drope":
        # sample_video: (N, T, H, W, 3)
        return [np.ascontiguousarray(sample_video[view_idx, -1]) for view_idx in range(sample_video.shape[0])]
    if mode == "concat_canvas":
        # sample_video: (T, H, N*W, 3)
        last = sample_video[-1]
        gen_num_views = int(getattr(model, "gen_num_views", 1))
        gen_width = int(getattr(model, "gen_width", last.shape[1] // max(gen_num_views, 1)))
        return [
            np.ascontiguousarray(last[:, view_idx * gen_width : (view_idx + 1) * gen_width])
            for view_idx in range(gen_num_views)
        ]
    # sample_video: (T, H, W, 3)
    return [np.ascontiguousarray(sample_video[-1])]


def video_to_display_frames(model: Any, sample_video: np.ndarray) -> list[np.ndarray]:
    """Convert one decoded WorldSync video sample to displayable RGB frames."""
    mode = str(getattr(model, "gen_multiview_mode", "primary"))
    if mode == "view_dependent_3drope":
        # (N,T,H,W,3) -> concatenate views horizontally per time step.
        frames = []
        for t_idx in range(sample_video.shape[1]):
            frames.append(np.concatenate([sample_video[v, t_idx] for v in range(sample_video.shape[0])], axis=1))
        return frames
    return [np.ascontiguousarray(frame) for frame in sample_video]


def gt_future_display_frames(sample: dict[str, Any], model: Any) -> list[np.ndarray]:
    mode = str(getattr(model, "gen_multiview_mode", "primary"))
    indices = list(getattr(model, "gen_future_indices", []))
    if not indices:
        indices = list(range(1, min(len(sample["image_future"]), int(getattr(model, "num_future_frames", 1))) + 1))
    frames = []
    for chunk_idx in indices:
        future_views = sample["image_future"][min(max(int(chunk_idx) - 1, 0), len(sample["image_future"]) - 1)]
        views = [image_to_uint8(view) for view in future_views]
        if mode in {"view_dependent_3drope", "concat_canvas"} and len(views) > 1:
            target_h = min(view.shape[0] for view in views)
            resized = [resize_to(view, target_h, int(round(view.shape[1] * target_h / view.shape[0]))) for view in views]
            frames.append(np.concatenate(resized, axis=1))
        else:
            frames.append(views[min(int(getattr(model, "gen_primary_view_index", 0)), len(views) - 1)])
    return frames


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError(f"no frames to write: {path}")
    try:
        import imageio

        with imageio.get_writer(path, fps=fps, codec="libx264") as writer:
            for frame in frames:
                writer.append_data(np.ascontiguousarray(frame.astype(np.uint8)))
        return
    except ModuleNotFoundError:
        pass

    import cv2

    first = np.ascontiguousarray(frames[0].astype(np.uint8))
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to open cv2 VideoWriter for {path}")
    try:
        for frame in frames:
            arr = resize_to(np.ascontiguousarray(frame.astype(np.uint8)), height, width)
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def make_gen_gt_grid(gen_frames: list[np.ndarray], gt_frames: list[np.ndarray]) -> list[np.ndarray]:
    """Return 2x3 comparison frames for 3-view WM output.

    ``video_to_display_frames`` and ``gt_future_display_frames`` already pack
    the three views horizontally as 1x3 strips.  Stack generated over GT so the
    comparison video is 2x3 instead of a hard-to-read 1x6 strip.
    """
    n = min(len(gen_frames), len(gt_frames))
    out = []
    for idx in range(n):
        top = gen_frames[idx]
        bottom = resize_to(gt_frames[idx], top.shape[0], top.shape[1])
        out.append(np.concatenate([top, bottom], axis=0))
    return out


def load_model(args: argparse.Namespace):
    import torch

    from starVLA.model.framework.base_framework import baseframework

    if args.text_embedding_cache_path is not None:
        os.environ["WANWORLD_TEXT_EMBEDDING_CACHE_PATH"] = str(args.text_embedding_cache_path.resolve())
    model = baseframework.from_pretrained(str(Path(args.ckpt).resolve()))
    if args.dtype == "bf16":
        model = model.to(torch.bfloat16)
    elif args.dtype == "fp16":
        model = model.to(torch.float16)
    model = model.to(args.device).eval()
    model.num_inference_timesteps = int(args.num_steps)
    return model, torch


def main() -> None:
    args = build_argparser().parse_args()
    ckpt_path = Path(args.ckpt).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    if args.max_chunks is not None and args.max_chunks <= 0:
        raise ValueError("--max-chunks must be positive")
    if args.num_steps <= 0:
        raise ValueError("--num-steps must be positive")

    cfg, cfg_path, data_cfg = load_eval_data_cfg(ckpt_path, args.config_yaml)
    data_cfg = patch_data_roots(
        data_cfg,
        clean_data_root_dir=args.clean_data_root_dir,
        enhanced_data_root_dir=args.enhanced_data_root_dir,
        data_root_dir=args.data_root_dir,
    )
    world_views = None
    action_chunk_size = int(cfg.framework.action_chunk_size)
    query_stride = int(args.query_stride or action_chunk_size)
    data_rel = args.data_rel or default_data_rel(args.task)

    run_dir = resolve_run_dir(ckpt_path)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path(DEFAULT_OUTPUT_ROOT) / run_dir.name / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        records = lightweight_clean_samples(data_cfg=data_cfg, data_rel=data_rel)
        source_id, selected_records = select_trajectory_records(
            records,
            trajectory_index=args.trajectory_index,
            query_stride=query_stride,
            max_chunks=args.max_chunks,
        )
        selected_records, skipped_starts = filter_complete_chunk_records(
            selected_records,
            future_horizon=action_chunk_size,
            include_padded_tail=args.include_padded_tail,
        )
        if not selected_records:
            raise RuntimeError("Selected Sim trajectory has no complete future chunk")
        starts = [int(sample.get("start", 0)) for sample in selected_records]
        write_selected_records_metadata(
            output_dir / "selected_trajectory.json",
            source_id=source_id,
            records=selected_records,
            data_rel=data_rel,
            config_path=cfg_path,
        )
        summary = {
            "dry_run": True,
            "ckpt": str(ckpt_path),
            "config": str(cfg_path),
            "output_dir": str(output_dir),
            "task": args.task,
            "data_rel": data_rel,
            "source_id": source_id,
            "starts": starts,
            "skipped_padded_starts": skipped_starts,
            "query_stride": query_stride,
            "action_chunk_size": action_chunk_size,
            "resolved_clean_data_root_dir": str(cfg_get(data_cfg, "clean_data_root_dir")),
            "resolved_enhanced_data_root_dir": str(cfg_get(data_cfg, "enhanced_data_root_dir")),
            "resolved_data_root_dir": str(cfg_get(data_cfg, "data_root_dir", "")),
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    else:
        dataset = build_single_dataset(data_cfg=data_cfg, data_rel=data_rel, task=args.task, ckpt_path=ckpt_path)
        source_id, selected_sample_records = select_trajectory_samples(
            dataset,
            trajectory_index=args.trajectory_index,
            query_stride=query_stride,
            max_chunks=args.max_chunks,
            action_chunk_size=action_chunk_size,
        )
        selected_sample_records, skipped_starts = filter_complete_chunk_records(
            selected_sample_records,
            future_horizon=action_chunk_size,
            include_padded_tail=args.include_padded_tail,
        )
        if not selected_sample_records:
            raise RuntimeError("Selected Sim trajectory has no complete future chunk")
        starts = [int(sample.get("start", 0)) for sample in selected_sample_records]
        selected_samples = [dataset_item_from_sample(dataset, sample) for sample in selected_sample_records]
        write_selected_sample_metadata(
            output_dir / "selected_trajectory.json",
            source_id=source_id,
            selected_samples=selected_sample_records,
            data_rel=data_rel,
            config_path=cfg_path,
        )
    save_observation_strip(output_dir / "conditioning_gt_observation_strip.png", selected_samples, starts)

    model, torch = load_model(args)
    current_views = [image_to_uint8(view) for view in selected_samples[0]["image"]]
    generated_episode_frames: list[np.ndarray] = []
    gt_episode_frames: list[np.ndarray] = []
    segment_records: list[dict[str, Any]] = []

    for segment_idx, (sample, start) in enumerate(zip(selected_samples, starts)):
        source_action = np.asarray(
            sample["action"],
            dtype=np.float32,
        )
        action = source_action
        example = {
            "lang": str(sample["lang"]),
            "image": current_views,
            "action": action,
            "value_gt": sample.get("value_gt", 1.0),
        }
        torch.cuda.synchronize() if str(args.device).startswith("cuda") and torch.cuda.is_available() else None
        t0 = time.perf_counter()
        with torch.inference_mode():
            result = model.inference(
                [example],
                mode="wm",
                num_steps=int(args.num_steps),
                seed=int(args.seed) + segment_idx,
                value_condition_label="expert",
            )
        torch.cuda.synchronize() if str(args.device).startswith("cuda") and torch.cuda.is_available() else None
        elapsed = time.perf_counter() - t0

        video_np = model._decoded_video_to_numpy_rgb(result["video"])[0]
        gen_frames = video_to_display_frames(model, video_np)
        generated_future_frames = gen_frames[1:] if len(gen_frames) > 1 else gen_frames
        gt_frames = gt_future_display_frames(sample, model)
        write_video(
            output_dir / "segments" / f"segment_{segment_idx:04d}_start_{start:06d}_generated.mp4",
            generated_future_frames,
            args.fps,
        )
        write_video(
            output_dir / "segments" / f"segment_{segment_idx:04d}_start_{start:06d}_gt_future.mp4", gt_frames, args.fps
        )
        write_video(
            output_dir / "segments" / f"segment_{segment_idx:04d}_start_{start:06d}_gen_vs_gt.mp4",
            make_gen_gt_grid(generated_future_frames, gt_frames),
            args.fps,
        )

        generated_episode_frames.extend(generated_future_frames)
        gt_episode_frames.extend(gt_frames)
        current_views = split_generated_last_views(model, video_np)
        segment_records.append(
            {
                "segment_index": segment_idx,
                "start": int(start),
                "elapsed_seconds": float(elapsed),
                "action_shape": list(source_action.shape),
                "model_action_shape": list(action.shape),
                "generated_video_shape": list(video_np.shape),
                "num_decoded_display_frames": len(gen_frames),
                "num_generated_display_frames": len(generated_future_frames),
                "num_gt_display_frames": len(gt_frames),
            }
        )

    write_video(output_dir / "autoregressive_generated.mp4", generated_episode_frames, args.fps)
    write_video(output_dir / "gt_future_reference.mp4", gt_episode_frames, args.fps)
    write_video(
        output_dir / "autoregressive_gen_vs_gt.mp4",
        make_gen_gt_grid(generated_episode_frames, gt_episode_frames),
        args.fps,
    )

    summary = {
        "ckpt": str(ckpt_path),
        "run_dir": str(run_dir),
        "config": str(cfg_path),
        "output_dir": str(output_dir),
        "task": args.task,
        "data_rel": data_rel,
        "source_id": source_id,
        "trajectory_index": int(args.trajectory_index),
        "starts": starts,
        "skipped_padded_starts": skipped_starts,
        "include_padded_tail": bool(args.include_padded_tail),
        "query_stride": int(query_stride),
        "action_chunk_size": int(action_chunk_size),
        "num_segments": len(segment_records),
        "wm_num_steps": int(args.num_steps),
        "gen_multiview_mode": str(getattr(model, "gen_multiview_mode", "unknown")),
        "gen_future_indices": [int(x) for x in getattr(model, "gen_future_indices", [])],
        "rollout_mode": "autoregressive_generated_last_frame_condition",
        "view_order": world_views,
        "segments": segment_records,
        "latency_seconds_mean": float(np.mean([record["elapsed_seconds"] for record in segment_records])),
        "artifacts": {
            "summary_json": str(output_dir / "summary.json"),
            "selected_trajectory_json": str(output_dir / "selected_trajectory.json"),
            "conditioning_gt_observation_strip": str(output_dir / "conditioning_gt_observation_strip.png"),
            "autoregressive_generated_mp4": str(output_dir / "autoregressive_generated.mp4"),
            "gt_future_reference_mp4": str(output_dir / "gt_future_reference.mp4"),
            "autoregressive_gen_vs_gt_mp4": str(output_dir / "autoregressive_gen_vs_gt.mp4"),
            "segments_dir": str(output_dir / "segments"),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
