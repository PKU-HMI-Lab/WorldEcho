"""Canonical ActionFollowingData loader for WanWorld RobotWin training.

This module intentionally keeps the output sample contract identical to the
WanWorld LeRobot loader: each item is a dict with ``action``, ``image``,
``image_future``, ``lang``, and ``value_gt``.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset, LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata
from starVLA.dataloader.robotwin import (
    DatasetSource as _DatasetSpec,
    training_sources,
)

logger = logging.getLogger(__name__)


VIEW_VIDEO_DIRS = {
    "cam_high": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}

VIEW_HDF5_KEYS = {
    "cam_high": ("observation/head_camera/rgb", "observations/head_camera/rgb"),
    "cam_left_wrist": ("observation/left_camera/rgb", "observations/left_camera/rgb"),
    "cam_right_wrist": ("observation/right_camera/rgb", "observations/right_camera/rgb"),
}

ACTION_HDF5_KEYS = ("delta_ee_action/vector", "action", "actions")
DEFAULT_LEROBOT_ROBOT_TYPE = "actionfollowing_delta_ee_rot6d32"


class _AttrDict(dict):
    """Small dict with attribute access for LeRobot data_cfg compatibility."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _cfg_clone_with(cfg: Any, **updates: Any) -> Any:
    values = {}
    if hasattr(cfg, "items"):
        try:
            values.update({str(key): value for key, value in cfg.items()})
        except Exception:
            pass
    elif hasattr(cfg, "__dict__"):
        values.update({key: value for key, value in vars(cfg).items() if not key.startswith("_")})
    values.update(updates)
    return _AttrDict(values)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _first_instruction(instruction_path: Path, fallback: str) -> str:
    if not instruction_path.is_file():
        return fallback
    payload = _read_json(instruction_path)
    for key in ("seen", "unseen"):
        values = payload.get(key)
        if isinstance(values, list) and values:
            return str(values[0])
    return fallback


def _image_size_from_cfg(data_cfg: Any) -> tuple[int, int] | None:
    image_size = _cfg_get(data_cfg, "image_size", None)
    if image_size is None:
        return None
    if isinstance(image_size, Iterable) and not isinstance(image_size, (str, bytes)):
        values = list(image_size)
        if len(values) != 2:
            raise ValueError(f"image_size must be int or [height, width], got {image_size!r}")
        return int(values[0]), int(values[1])
    size = int(image_size)
    return size, size


def _resize_pil(image: Image.Image, image_size: tuple[int, int] | None) -> Image.Image:
    if image_size is None:
        return image
    height, width = image_size
    if image.size == (width, height):
        return image
    return image.resize((width, height))


def _load_action(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected action.npy shape [T,D], got {arr.shape} at {path}")
    return arr


def _load_hdf5_action(hdf5_path: Path, key: str) -> np.ndarray:
    if not hdf5_path.is_file():
        raise FileNotFoundError(hdf5_path)
    import h5py

    with h5py.File(hdf5_path, "r") as f:
        if key not in f:
            raise KeyError(f"{key} missing in {hdf5_path}")
        arr = np.asarray(f[key]).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected HDF5 action shape [T,D], got {arr.shape} at {hdf5_path}:{key}")
    return arr


def _make_padding_collate_fn(
    action_dim: int,
    action_horizon: int,
    state_dim: int | None = None,
    state_horizon: int | None = None,
):
    def _pad_array(arr: np.ndarray, target_time: int, target_dim: int, name: str) -> np.ndarray:
        arr = np.asarray(arr)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"expected {name} shape [T,D], got {arr.shape}")
        t, d = arr.shape
        if d > target_dim:
            raise ValueError(f"{name} dim ({d}) exceeds target dim ({target_dim})")
        if t > target_time:
            raise ValueError(f"{name} chunk length ({t}) exceeds target chunk length ({target_time})")
        if t == target_time and d == target_dim:
            return arr
        padded = np.zeros((target_time, target_dim), dtype=arr.dtype)
        padded[:t, :d] = arr
        return padded

    def padding_collate_fn(batch):
        for sample in batch:
            if "action" in sample:
                sample["action"] = _pad_array(sample["action"], action_horizon, action_dim, "action")
            if state_dim is not None and "state" in sample:
                sample["state"] = _pad_array(
                    sample["state"],
                    sample["state"].shape[0],
                    state_dim,
                    "state",
                )
            if state_dim is not None and "state_future" in sample:
                sample["state_future"] = _pad_array(
                    sample["state_future"],
                    state_horizon or sample["state_future"].shape[0],
                    state_dim,
                    "state_future",
                )
        return batch

    return padding_collate_fn


def _read_video_frames(video_path: Path, indices: list[int], image_size: tuple[int, int] | None) -> list[Image.Image]:
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if not indices:
        return []

    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0))
        max_idx = len(vr) - 1
        safe_indices = [min(max(int(idx), 0), max_idx) for idx in indices]
        frames_np = vr.get_batch(safe_indices).asnumpy()
        return [_resize_pil(Image.fromarray(frame), image_size) for frame in frames_np]
    except Exception as decord_exc:
        logger.debug("decord failed for %s, falling back to cv2: %s", video_path, decord_exc)

    try:
        import av

        wanted = [int(idx) for idx in indices]
        wanted_set = set(wanted)
        max_wanted = max(wanted)
        decoded: dict[int, Image.Image] = {}
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for frame_idx, frame in enumerate(container.decode(stream)):
                if frame_idx in wanted_set:
                    frame_rgb = frame.to_ndarray(format="rgb24")
                    decoded[frame_idx] = _resize_pil(Image.fromarray(frame_rgb), image_size)
                    if len(decoded) == len(wanted_set):
                        break
                if frame_idx >= max_wanted:
                    break
        if len(decoded) == len(wanted_set):
            return [decoded[int(idx)] for idx in indices]
    except Exception as av_exc:
        logger.debug("pyav failed for %s, falling back to cv2: %s", video_path, av_exc)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")

    frames: list[Image.Image] = []
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"failed to read frame {idx} from {video_path}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(_resize_pil(Image.fromarray(frame_rgb), image_size))
    finally:
        cap.release()
    return frames


def _array_to_pil_rgb(frame: np.ndarray, image_size: tuple[int, int] | None) -> Image.Image:
    if isinstance(frame, (bytes, bytearray, np.bytes_)):
        return _resize_pil(Image.open(BytesIO(bytes(frame))).convert("RGB"), image_size)
    arr = np.asarray(frame)
    if arr.shape == () and arr.dtype.kind in {"S", "O"}:
        return _resize_pil(Image.open(BytesIO(bytes(arr.item()))).convert("RGB"), image_size)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            max_value = float(np.nanmax(arr)) if arr.size else 1.0
            if max_value <= 1.5:
                arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return _resize_pil(Image.fromarray(arr), image_size)


def _read_hdf5_frames(
    hdf5_path: Path,
    view_keys: dict[str, str],
    views: list[str],
    indices: list[int],
    image_size: tuple[int, int] | None,
) -> dict[str, list[Image.Image]]:
    if not hdf5_path.is_file():
        raise FileNotFoundError(hdf5_path)
    import h5py

    out: dict[str, list[Image.Image]] = {}
    with h5py.File(hdf5_path, "r") as f:
        for view in views:
            key = view_keys[view]
            ds = f[key]
            max_idx = int(ds.shape[0]) - 1
            safe_indices = [min(max(int(idx), 0), max_idx) for idx in indices]
            out[view] = [_array_to_pil_rgb(ds[idx], image_size) for idx in safe_indices]
    return out


def _first_existing_hdf5_key(hdf5_path: Path, candidates: tuple[str, ...]) -> str | None:
    if not hdf5_path.is_file():
        return None
    import h5py

    with h5py.File(hdf5_path, "r") as f:
        for key in candidates:
            if key in f:
                return key
    return None


def _list_dirs(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(p for p in path.iterdir() if p.is_dir())


def _find_sample_dirs(dataset_dir: Path) -> list[Path]:
    """Find canonical sample dirs without per-entry Python stat storms."""
    try:
        return sorted(Path(entry.path) for entry in os.scandir(dataset_dir) if entry.is_dir())
    except Exception:
        return _list_dirs(dataset_dir)


def _window_starts(source_length: int, action_horizon: int, unit_level: str) -> list[int]:
    """Canonical ActionFollowing windows.

    Trajectory-level records use stride-1 action chunks. Chunk-level records are
    already atomic samples and therefore expose a single local start.
    """
    if str(unit_level).lower() == "chunk":
        return [0]
    if source_length <= action_horizon:
        return [0]
    return list(range(0, source_length - action_horizon + 1))


def _canonical_family(raw_family: str) -> str:
    family = str(raw_family).strip().lower()
    if family in {"clean", "expert_clean", "demo_clean", "demo_clean_zed2i_visible"}:
        return "clean"
    if family in {"randomized", "demo_randomized", "demo_randomized_zed2i_visible"}:
        return "randomized"
    if family.startswith("perturbed"):
        return "perturbed"
    if family.startswith("random_feasible"):
        return "random_feasible"
    if family.startswith("counterfactual"):
        return "counterfactual_replay"
    if family.startswith("exploration") or family.startswith("policy_rollout"):
        return "exploration"
    return family


class ActionFollowingSingleDataset(Dataset):
    """Single canonical ActionFollowingData family/task dataset."""

    def __init__(self, spec: _DatasetSpec, clean_root: Path, enhanced_root: Path, data_cfg: Any):
        self.spec = spec
        self.clean_root = clean_root
        self.enhanced_root = enhanced_root
        self.data_cfg = data_cfg
        self.image_size = _image_size_from_cfg(data_cfg)
        self.action_horizon = int(_cfg_get(data_cfg, "n_action_steps", 32))
        self.future_horizon = int(_cfg_get(data_cfg, "n_future_steps", self.action_horizon))
        self.action_dim = int(_cfg_get(data_cfg, "action_dim", 14))
        self.state_dim = int(_cfg_get(data_cfg, "state_dim", self.action_dim))
        self.include_future_state = _as_bool(_cfg_get(data_cfg, "include_future_state", False))
        self.backend = str(_cfg_get(data_cfg, "backend", "canonical")).lower()
        self.views = list(_cfg_get(data_cfg, "views", ["cam_high"]))
        for view in self.views:
            if view not in VIEW_VIDEO_DIRS:
                raise ValueError(
                    f"unsupported ActionFollowingData view {view!r}; expected one of {sorted(VIEW_VIDEO_DIRS)}"
                )
        self.dataset_name = spec.rel_path
        self.tag = 0
        self.lerobot_dataset = None
        if str(_cfg_get(data_cfg, "spatial_condition_type", "none")).lower() != "none":
            raise ValueError("WorldSync uses numerical action conditioning; spatial variants are not supported")

        if self.backend in {"lerobot", "lerobot_mirror", "lerobot_rot6d"}:
            dataset_root = enhanced_root
            if spec.kind == "clean_lerobot":
                dataset_root = clean_root
            elif spec.kind == "randomized_lerobot":
                randomized_root_value = str(_cfg_get(data_cfg, "randomized_data_root_dir", "")).strip()
                if not randomized_root_value:
                    raise ValueError("randomized_data_root_dir is required for randomized_lerobot datasets")
                dataset_root = Path(randomized_root_value)
            elif spec.kind != "enhanced_canonical":
                raise ValueError(f"unsupported ActionFollowingData dataset kind: {spec.kind}")
            self.samples = self._index_lerobot_mirror(dataset_root / spec.rel_path)
        elif spec.kind == "clean_lerobot":
            self.samples = self._index_clean_lerobot(clean_root / spec.rel_path)
        elif spec.kind == "enhanced_canonical":
            self.samples = self._index_enhanced(enhanced_root / spec.rel_path)
        else:
            raise ValueError(f"unsupported ActionFollowingData dataset kind: {spec.kind}")

        if not self.samples:
            raise ValueError(f"no samples found for {spec.rel_path}")

        self.trajectory_lengths = np.array([sample["length"] for sample in self.samples], dtype=np.int64)
        self.trajectory_ids = list(range(len(self.samples)))
        self.all_steps = [(idx, 0) for idx in range(len(self.samples))]

    def _make_lerobot_dataset(self, dataset_dir: Path) -> LeRobotSingleDataset:
        robot_type = str(_cfg_get(self.data_cfg, "lerobot_robot_type", DEFAULT_LEROBOT_ROBOT_TYPE))
        data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
        data_cfg = _cfg_clone_with(
            self.data_cfg,
            lerobot_version=_cfg_get(self.data_cfg, "lerobot_version", "v3.0"),
            n_future_steps=self.future_horizon,
            image_size=_cfg_get(self.data_cfg, "image_size", None),
            action_mode=_cfg_get(self.data_cfg, "action_mode", "abs"),
        )
        if data_cfg["image_size"] is None:
            data_cfg.pop("image_size", None)
        cache_root = _cfg_get(self.data_cfg, "steps_cache_dir", None)
        steps_cache_path = (
            Path(cache_root) / self.spec.kind / self.spec.rel_path / "steps.json"
            if cache_root else None
        )
        dataset = LeRobotSingleDataset(
            dataset_path=dataset_dir,
            modality_configs=data_config.modality_config(),
            transforms=data_config.transform(),
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            video_backend=str(_cfg_get(self.data_cfg, "video_backend", "torchvision_av")),
            data_cfg=data_cfg,
            steps_cache_path=steps_cache_path,
        )
        dataset.set_transforms_metadata(dataset.metadata)
        return dataset

    def _index_lerobot_mirror(self, dataset_dir: Path) -> list[dict[str, Any]]:
        if not dataset_dir.is_dir():
            raise FileNotFoundError(dataset_dir)
        self.lerobot_dataset = self._make_lerobot_dataset(dataset_dir)
        unit_level = "chunk" if self.spec.rel_path.startswith("perturbed/") else "trajectory"
        family = _canonical_family(self.spec.rel_path.split("/", 1)[0])
        samples = []
        for trajectory_id, trajectory_length in zip(
            self.lerobot_dataset.trajectory_ids,
            self.lerobot_dataset.trajectory_lengths,
        ):
            source_length = int(trajectory_length)
            for start in _window_starts(source_length, self.action_horizon, unit_level=unit_level):
                samples.append(
                    {
                        "family": family,
                        "unit_level": unit_level,
                        "trajectory_id": int(trajectory_id),
                        "start": int(start),
                        "source_length": source_length,
                        "frame_length": source_length,
                        "length": max(1, int(source_length - start)),
                    }
                )
        return samples

    def _index_clean_lerobot(self, dataset_dir: Path) -> list[dict[str, Any]]:
        if not dataset_dir.is_dir():
            raise FileNotFoundError(dataset_dir)
        parquet_files = sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"no LeRobot parquet under {dataset_dir / 'data'}")
        df = pd.concat([pd.read_parquet(path) for path in parquet_files], ignore_index=True)
        if "episode_index" not in df.columns or "action" not in df.columns:
            raise ValueError(f"missing required columns in {dataset_dir}")

        task_text = self.spec.task.replace("_", " ")
        tasks_path = dataset_dir / "meta" / "tasks.parquet"
        if tasks_path.is_file():
            tasks_df = pd.read_parquet(tasks_path)
            if "task" in tasks_df.columns and len(tasks_df) > 0:
                task_text = str(tasks_df.iloc[0]["task"])

        video_paths = {
            view: sorted((dataset_dir / "videos" / video_dir).glob("chunk-*/file-*.mp4"))
            for view, video_dir in VIEW_VIDEO_DIRS.items()
        }
        for view in self.views:
            if not video_paths[view]:
                raise FileNotFoundError(f"missing {view} videos under {dataset_dir / 'videos'}")
        selected_video_paths = {view: video_paths[view][0] for view in self.views}
        family = "randomized" if self.spec.rel_path.startswith("demo_randomized") else "clean"

        samples = []
        for episode_index, group in df.groupby("episode_index", sort=True):
            group = group.sort_values("frame_index")
            actions = np.stack(group["action"].to_numpy()).astype(np.float32)
            if actions.shape[0] < 1:
                continue
            if "index" in group.columns:
                video_indices = group["index"].to_numpy(dtype=np.int64)
            else:
                video_indices = group["frame_index"].to_numpy(dtype=np.int64)
            source_length = int(actions.shape[0])
            for start in _window_starts(source_length, self.action_horizon, unit_level="trajectory"):
                samples.append(
                    {
                        "path": dataset_dir,
                        "source_id": f"{dataset_dir}::episode:{int(episode_index)}",
                        "task": self.spec.task,
                        "language": task_text,
                        "family": family,
                        "unit_level": "trajectory",
                        "action": actions,
                        "start": int(start),
                        "source_length": source_length,
                        "frame_length": source_length,
                        "length": int(source_length - start),
                        "video_paths": selected_video_paths,
                        "base_index": int(video_indices[start]),
                    }
                )
        return samples

    def _index_enhanced(self, dataset_dir: Path) -> list[dict[str, Any]]:
        if not dataset_dir.is_dir():
            raise FileNotFoundError(dataset_dir)
        samples = []
        sample_dirs = _find_sample_dirs(dataset_dir)
        hdf5_view_keys_template = None
        hdf5_action_key_template = None
        for probe_dir in sample_dirs:
            probe_hdf5 = probe_dir / "data.hdf5"
            hdf5_action_key_template = _first_existing_hdf5_key(probe_hdf5, ACTION_HDF5_KEYS)
            if hdf5_action_key_template is not None:
                break
        if len(self.views) > 1:
            for probe_dir in sample_dirs:
                probe_hdf5 = probe_dir / "data.hdf5"
                if not probe_hdf5.is_file():
                    continue
                probe_keys = {}
                for view in self.views:
                    key = _first_existing_hdf5_key(probe_hdf5, VIEW_HDF5_KEYS[view])
                    if key is not None:
                        probe_keys[view] = key
                if len(probe_keys) == len(self.views):
                    hdf5_view_keys_template = probe_keys
                    break
            if hdf5_view_keys_template is None:
                raise FileNotFoundError(f"missing enhanced HDF5 view keys for views={self.views} under {dataset_dir}")

        for sample_dir in sample_dirs:
            action_path = sample_dir / "action.npy"
            video_path = sample_dir / "video.mp4"
            hdf5_path = sample_dir / "data.hdf5"
            sample_json = sample_dir / "sample.json"
            unit_level = "chunk" if self.spec.rel_path.startswith("perturbed/") else "trajectory"
            family = _canonical_family(self.spec.rel_path.split("/", 1)[0])
            action_shape = ()
            try:
                sample_meta = _read_json(sample_json)
                unit_level = str(sample_meta.get("unit_level", unit_level))
                family = _canonical_family(sample_meta.get("family", family))
                action_shape = tuple(sample_meta.get("action_shape", ()))
            except FileNotFoundError:
                sample_meta = {}
            except OSError:
                sample_meta = {}
            hdf5_action_key = hdf5_action_key_template
            if len(action_shape) == 0:
                action_shape = self._infer_enhanced_action_shape(hdf5_path, action_path)
            if len(action_shape) != 2 or int(action_shape[1]) != self.action_dim:
                raise ValueError(f"expected action.npy shape [T,{self.action_dim}], got {action_shape} at {action_path}")
            action_length = int(action_shape[0])
            frame_length = int(sample_meta.get("length", action_length))
            source_length = action_length if unit_level.lower() == "chunk" else frame_length
            hdf5_view_keys = hdf5_view_keys_template or {}
            for start in _window_starts(source_length, self.action_horizon, unit_level=unit_level):
                samples.append(
                    {
                        "path": sample_dir,
                        "source_id": str(sample_dir),
                        "action_path": action_path,
                        "hdf5_action_key": hdf5_action_key,
                        "sample_json": sample_json,
                        "instruction_json": sample_dir / "instruction.json",
                        "family": family,
                        "unit_level": unit_level,
                        "start": int(start),
                        "source_length": source_length,
                        "frame_length": frame_length,
                        "length": max(1, int(frame_length - start)),
                        "video_path": video_path,
                        "hdf5_path": hdf5_path,
                        "hdf5_view_keys": hdf5_view_keys,
                        "base_index": int(start),
                    }
                )
        return samples

    def _infer_enhanced_action_shape(self, hdf5_path: Path, action_path: Path) -> tuple[int, int]:
        if hdf5_path.is_file():
            try:
                import h5py

                with h5py.File(hdf5_path, "r") as f:
                    for key in (
                        "delta_ee_action/vector",
                        "action",
                        "actions",
                    ):
                        if key in f:
                            shape = f[key].shape
                            if len(shape) == 2:
                                return int(shape[0]), int(shape[1])
                    for candidates in VIEW_HDF5_KEYS.values():
                        for key in candidates:
                            if key in f:
                                return int(f[key].shape[0] - 1), self.action_dim
            except OSError:
                pass
        return tuple(np.load(action_path, mmap_mode="r").shape)

    def __len__(self) -> int:
        return len(self.samples)

    def _pad_action(self, action: np.ndarray) -> np.ndarray:
        if action.shape[0] >= self.action_horizon:
            return action[: self.action_horizon].astype(np.float16)
        padded = np.zeros((self.action_horizon, action.shape[1]), dtype=np.float32)
        padded[: action.shape[0]] = action
        if action.shape[0] > 0:
            padded[action.shape[0] :] = action[-1]
        return padded.astype(np.float16)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index % len(self.samples)]
        if self.lerobot_dataset is not None:
            return self._get_lerobot_item(sample)
        action_array = sample.get("action")
        if action_array is None:
            hdf5_action_key = sample.get("hdf5_action_key")
            if hdf5_action_key:
                action_array = _load_hdf5_action(sample["hdf5_path"], hdf5_action_key)
            else:
                action_array = _load_action(sample["action_path"])
        start = max(0, int(sample.get("start", 0)))
        action = self._pad_action(action_array[start : start + self.action_horizon])
        sample_json = sample.get("sample_json")
        if sample_json is not None:
            sample_meta = _read_json(sample_json)
            task = str(sample_meta.get("task", self.spec.task))
            length = int(sample.get("length", sample_meta.get("length", action_array.shape[0])))
            language = _first_instruction(sample["instruction_json"], task.replace("_", " "))
        else:
            length = int(sample["length"])
            language = sample["language"]
        local_max_offset = max(0, length - 1)
        base_index = max(0, int(sample.get("base_index", 0)))
        max_frame = base_index + local_max_offset
        future_indices = [min(base_index + i + 1, max_frame) for i in range(self.future_horizon)]
        frame_indices = [base_index] + future_indices
        if "video_paths" in sample:
            frames_by_view = {
                view: _read_video_frames(sample["video_paths"][view], frame_indices, self.image_size)
                for view in self.views
            }
        elif len(self.views) > 1 and sample.get("hdf5_view_keys"):
            frames_by_view = _read_hdf5_frames(
                sample["hdf5_path"],
                sample["hdf5_view_keys"],
                self.views,
                frame_indices,
                self.image_size,
            )
        else:
            frames = _read_video_frames(sample["video_path"], frame_indices, self.image_size)
            frames_by_view = {self.views[0]: frames}

        current_views = [frames_by_view[view][0] for view in self.views]
        image_future = [[frames_by_view[view][i] for view in self.views] for i in range(1, len(frame_indices))]
        return {
            "action": action,
            "image": current_views,
            "image_future": image_future,
            "image_view_names": list(self.views),
            "lang": language,
            "language": language,
            "value_gt": self.spec.value_gt,
        }

    def _get_lerobot_item(self, sample: dict[str, Any]) -> dict[str, Any]:
        assert self.lerobot_dataset is not None
        raw_data = self.lerobot_dataset.get_step_data(sample["trajectory_id"], sample["start"])
        self.lerobot_dataset._wanworld_current_trajectory_id = int(sample["trajectory_id"])
        data = self.lerobot_dataset.transforms(raw_data)
        out = self.lerobot_dataset._pack_sample(
            data,
            trajectory_id=sample["trajectory_id"],
            base_index=sample["start"],
        )
        out["value_gt"] = self.spec.value_gt
        out["family"] = sample["family"]
        out["image_view_names"] = [
            str(video_key).rsplit(".", 1)[-1] for video_key in self.lerobot_dataset.modality_keys["video"]
        ]
        action = np.asarray(out["action"])
        if action.ndim != 2 or action.shape[1] != self.action_dim:
            raise ValueError(
                f"expected LeRobot action shape [T,{self.action_dim}], " f"got {action.shape} for {self.spec.rel_path}"
            )
        if action.shape[0] != self.action_horizon:
            out["action"] = self._pad_action(action.astype(np.float32))
        if self.include_future_state:
            _raw_current, state_current = self._get_lerobot_state_indices(
                sample,
                np.asarray([int(sample["start"])], dtype=np.int64),
            )
            _raw_future, state_future = self._get_lerobot_future_state(sample)
            out["state_current"] = state_current[0]
            out["state_future"] = state_future
        return out

    def _get_lerobot_future_state(
        self,
        sample: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        start = int(sample["start"])
        future_base_indices = np.arange(
            start + 1,
            start + self.future_horizon + 1,
            dtype=np.int64,
        )
        return self._get_lerobot_state_indices(sample, future_base_indices)

    def _get_lerobot_state_indices(
        self,
        sample: dict[str, Any],
        base_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.lerobot_dataset is not None
        state_keys = list(self.lerobot_dataset.modality_keys.get("state", []))
        if not state_keys:
            raise ValueError(f"No state keys available for {self.spec.rel_path}")
        trajectory_id = int(sample["trajectory_id"])
        cached_id = getattr(self.lerobot_dataset, "_wanworld_current_trajectory_id", None)
        trajectory_data = self.lerobot_dataset.curr_traj_data
        if cached_id != trajectory_id or trajectory_data is None:
            trajectory_data = self.lerobot_dataset.get_trajectory_data(trajectory_id)
            self.lerobot_dataset.curr_traj_data = trajectory_data
            self.lerobot_dataset._wanworld_current_trajectory_id = trajectory_id
        trajectory_index = self.lerobot_dataset.get_trajectory_index(trajectory_id)
        max_length = int(self.lerobot_dataset.trajectory_lengths[trajectory_index])
        requested_indices = np.asarray(base_indices, dtype=np.int64)
        state_raw = {}
        for state_key in state_keys:
            offsets = np.asarray(self.lerobot_dataset.delta_indices[state_key], dtype=np.int64)
            if offsets.shape != (1,) or int(offsets[0]) != 0:
                raise ValueError(
                    "WanWorld state extraction requires one current observation, "
                    f"got offsets={offsets.tolist()} for {state_key}"
                )
            subkey = state_key.removeprefix("state.")
            state_meta = self.lerobot_dataset.lerobot_modality_meta.state[subkey]
            source_key = state_meta.original_key or subkey
            if source_key not in trajectory_data.columns:
                raise KeyError(f"{source_key} missing in trajectory {trajectory_id}")
            values = np.stack(trajectory_data[source_key])
            dimensions = np.arange(state_meta.start, state_meta.end)
            state_cfg = self.lerobot_dataset.metadata.modalities.state[subkey]
            state_raw[state_key] = self.lerobot_dataset.retrieve_data_and_pad(
                array=values[:, dimensions],
                step_indices=requested_indices + int(offsets[0]),
                max_length=max_length,
                padding_strategy="first_last" if state_cfg.absolute else "zero",
            )
        state_data = self.lerobot_dataset.apply_state_transforms(state_raw)
        state_raw_parts = [np.asarray(state_raw[state_key], dtype=np.float32) for state_key in state_keys]
        state_parts = [np.asarray(state_data[state_key], dtype=np.float32) for state_key in state_keys]
        raw = np.concatenate(state_raw_parts, axis=1).astype(np.float16)
        state = np.concatenate(state_parts, axis=1)
        return raw, state.astype(np.float16)


class ActionFollowingMixtureDataset(Dataset):
    """Uniform sampling over all indexed ActionFollowing chunks."""

    def __init__(
        self,
        datasets: list[ActionFollowingSingleDataset],
        seed: int = 42,
    ):
        self.datasets = list(datasets)
        if len(self.datasets) == 0:
            raise ValueError("empty ActionFollowing mixture")
        self.seed = seed
        self.dataset_name = "actionfollowing_mixture"
        self._epoch = mp.Value("q", 0)
        self._epoch_sampling_cache: tuple[int, int, int, int, float] | None = None
        self._family_counts = Counter()
        self._dataset_family_counts: list[Counter] = []
        self._sample_index: list[tuple[int, int]] = []
        self._sample_families: list[str] = []

        for dataset_index, dataset in enumerate(self.datasets):
            dataset_counts = Counter()
            for sample_index, sample in enumerate(dataset.samples):
                family = _canonical_family(sample.get("family", dataset.spec.rel_path.split("/", 1)[0]))
                dataset_counts[family] += 1
                self._family_counts[family] += 1
                self._sample_index.append((dataset_index, sample_index))
                self._sample_families.append(family)
            self._dataset_family_counts.append(dataset_counts)

        sample_count = len(self._sample_index)
        if sample_count == 0:
            raise ValueError("empty ActionFollowing sample index")
        self._sample_cdf = np.arange(1, sample_count + 1, dtype=np.float64) / sample_count
        self._dataset_probabilities = np.asarray(
            [len(dataset.samples) / sample_count for dataset in self.datasets], dtype=np.float64
        )
        self._family_probabilities = {
            family: count / sample_count for family, count in self._family_counts.items()
        }
        self._merged_lerobot_metadata = self._build_merged_lerobot_metadata()
        if self._merged_lerobot_metadata is not None:
            for dataset in self.datasets:
                if dataset.lerobot_dataset is not None:
                    dataset.lerobot_dataset.set_transforms_metadata(self._merged_lerobot_metadata)

    @staticmethod
    def _coprime_multiplier(length: int, rng: random.Random) -> int:
        if length <= 1:
            return 1
        candidate = rng.randrange(1, length)
        while math.gcd(candidate, length) != 1:
            candidate = (candidate + 1) % length
            if candidate == 0:
                candidate = 1
        return candidate

    def _sampling_parameters(self, epoch: int, length: int) -> tuple[int, int, float]:
        cache = self._epoch_sampling_cache
        if cache is not None and cache[0] == epoch and cache[1] == length:
            return cache[2], cache[3], cache[4]
        rng = random.Random(self.seed + (epoch + 1) * 1000003 + length * 9176)
        multiplier = self._coprime_multiplier(length, rng)
        offset = rng.randrange(length) if length > 1 else 0
        fractional_shift = rng.random()
        self._epoch_sampling_cache = (epoch, length, multiplier, offset, fractional_shift)
        return multiplier, offset, fractional_shift

    def _sample_cdf_index(self, index: int, epoch: int, length: int) -> int:
        if length <= 0:
            raise ValueError(f"sampling length must be positive, got {length}")
        multiplier, offset, fractional_shift = self._sampling_parameters(epoch, length)
        stratified_rank = (multiplier * (int(index) % length) + offset) % length
        sample_quantile = (float(stratified_rank) + fractional_shift) / float(length)
        sample_cdf_index = int(np.searchsorted(self._sample_cdf, sample_quantile, side="right"))
        return min(sample_cdf_index, len(self._sample_index) - 1)

    def __len__(self) -> int:
        return int(sum(len(dataset) for dataset in self.datasets))

    def set_epoch(self, epoch: int) -> None:
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)
        self._epoch_sampling_cache = None

    @property
    def family_effective_counts(self) -> dict[str, int]:
        return {family: int(self._family_counts[family]) for family in sorted(self._family_counts)}

    @property
    def family_probabilities(self) -> dict[str, float]:
        return {family: float(self._family_probabilities[family]) for family in sorted(self._family_probabilities)}

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_cdf_index = self._sample_cdf_index(
            index=index,
            epoch=int(self._epoch.value),
            length=len(self),
        )
        dataset_index, sample_index = self._sample_index[sample_cdf_index]
        dataset = self.datasets[dataset_index]
        return dataset[sample_index]

    def audit_sampling(
        self,
        num_samples: int = 10000,
        seed: int = 20260630,
        epoch: int = 0,
    ) -> dict[str, Any]:
        counts = Counter()
        old_seed = self.seed
        old_cache = self._epoch_sampling_cache
        self.seed = int(seed)
        self._epoch_sampling_cache = None
        for i in range(int(num_samples)):
            sample_cdf_index = self._sample_cdf_index(
                index=i,
                epoch=int(epoch),
                length=int(num_samples),
            )
            counts[self._sample_families[sample_cdf_index]] += 1
        self.seed = old_seed
        self._epoch_sampling_cache = old_cache
        total = float(sum(counts.values()))
        observed = {family: float(counts.get(family, 0) / total) for family in sorted(self._family_counts)}
        target = self.family_probabilities
        max_abs_error = max(abs(observed.get(family, 0.0) - target.get(family, 0.0)) for family in target)
        return {
            "num_samples": int(num_samples),
            "seed": int(seed),
            "epoch": int(epoch),
            "family_counts": dict(counts),
            "observed_family_probabilities": observed,
            "target_family_probabilities": target,
            "expected_family_probabilities": self.family_probabilities,
            "max_abs_error": float(max_abs_error),
        }

    def save_dataset_statistics(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"new_embodiment": self._build_statistics_payload()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        sampling_metadata = {
            "format": "actionfollowing_canonical_wanworld_v1",
            "datasets": [
                {
                    "name": dataset.dataset_name,
                    "length": len(dataset),
                    "value_gt": float(dataset.spec.value_gt),
                    "task": dataset.spec.task,
                    "kind": dataset.spec.kind,
                    "families": dict(self._dataset_family_counts[i]),
                }
                for i, dataset in enumerate(self.datasets)
            ],
            "family_effective_counts": self.family_effective_counts,
            "family_probabilities": self.family_probabilities,
        }
        path.with_name("actionfollowing_sampling_metadata.json").write_text(
            json.dumps(sampling_metadata, indent=2),
            encoding="utf-8",
        )

    def _iter_lerobot_dataset_pairs(self) -> list[tuple[int, LeRobotSingleDataset]]:
        return [
            (index, dataset.lerobot_dataset)
            for index, dataset in enumerate(self.datasets)
            if dataset.lerobot_dataset is not None
        ]

    def _build_merged_lerobot_metadata(self) -> DatasetMetadata | None:
        pairs = self._iter_lerobot_dataset_pairs()
        if not pairs:
            return None
        indices = [index for index, _dataset in pairs]
        lerobot_datasets = [dataset for _index, dataset in pairs]
        probabilities = self._dataset_probabilities[indices].tolist()
        base_payload = lerobot_datasets[0].metadata.model_dump(mode="json")
        base_payload["statistics"]["action"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[
                dataset.metadata.model_dump(mode="json")["statistics"]["action"] for dataset in lerobot_datasets
            ],
            dataset_sampling_weights=probabilities,
            percentile_mixing_method="min_max",
        )
        base_payload["statistics"]["state"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[
                dataset.metadata.model_dump(mode="json")["statistics"]["state"] for dataset in lerobot_datasets
            ],
            dataset_sampling_weights=probabilities,
            percentile_mixing_method="min_max",
        )
        return DatasetMetadata.model_validate(base_payload)

    def _build_statistics_payload(self) -> dict[str, Any]:
        merged_metadata = self._merged_lerobot_metadata
        if merged_metadata is None:
            action_dim = int(_cfg_get(self.datasets[0].data_cfg, "action_dim", 14))
            return {
                "action": {"normalization_mode": "none", "action_dim": action_dim},
                "state": {"normalization_mode": "none", "state_dim": action_dim},
            }
        action_stats = merged_metadata.statistics.action
        state_stats = merged_metadata.statistics.state
        robot_type = str(_cfg_get(self.datasets[0].data_cfg, "lerobot_robot_type", DEFAULT_LEROBOT_ROBOT_TYPE))
        data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]

        action_normalization_modes = getattr(data_config, "action_normalization_modes", None)
        if action_normalization_modes is None:
            action_normalization_modes = {}
            for transform in getattr(data_config.transform(), "transforms", ()):
                for key, mode in getattr(transform, "normalization_modes", {}).items():
                    if key.startswith("action."):
                        action_normalization_modes[key] = mode

        def combine(keys, stats_map):
            ordered = []
            for key in keys:
                name = key.split(".", 1)[1]
                stat_obj = _cfg_get(stats_map, name)
                if hasattr(stat_obj, "model_dump"):
                    ordered.append(stat_obj.model_dump(mode="json"))
                else:
                    ordered.append(stat_obj)
            return {
                stat_name: [value for stat in ordered for value in stat[stat_name]]
                for stat_name in ("min", "max", "mean", "std", "q01", "q99")
            }

        action = combine(data_config.action_keys, action_stats)
        state = combine(data_config.state_keys, state_stats)
        action["normalization_modes"] = [
            action_normalization_modes.get(key, "none")
            for key in data_config.action_keys
            for _ in range(len(_cfg_get(_cfg_get(action_stats, key.split(".", 1)[1]), "mean")))
        ]
        action["mask"] = [mode == "min_max" for mode in action["normalization_modes"]]
        return {"action": action, "state": state}


ACTIONFOLLOWING_NAMED_MIXTURES = {"robotwin": training_sources}


def collate_fn(batch):
    return batch


def get_vla_dataset(data_cfg: Any, mode: str = "train", seed: int = 42, **_: Any) -> ActionFollowingMixtureDataset:
    data_mix = str(data_cfg.data_mix)
    if data_mix not in ACTIONFOLLOWING_NAMED_MIXTURES:
        raise KeyError(f"unknown ActionFollowingData mix: {data_mix}")

    backend = str(_cfg_get(data_cfg, "backend", "canonical")).lower()
    if backend != "lerobot_rot6d":
        raise ValueError("WorldSync training requires backend='lerobot_rot6d' with Rot6D20 actions")
    if str(_cfg_get(data_cfg, "lerobot_robot_type", DEFAULT_LEROBOT_ROBOT_TYPE)) != DEFAULT_LEROBOT_ROBOT_TYPE:
        raise ValueError("WorldSync training requires the actionfollowing_delta_ee_rot6d32 data schema")
    if int(_cfg_get(data_cfg, "action_dim", 20)) != 20 or int(_cfg_get(data_cfg, "state_dim", 20)) != 20:
        raise ValueError("WorldSync training requires 20D actions and states")
    if int(_cfg_get(data_cfg, "action_horizon", 32)) != 32:
        raise ValueError("WorldSync training requires 32 actions per chunk")
    clean_root = Path(str(_cfg_get(data_cfg, "clean_data_root_dir", "")))
    enhanced_root = Path(str(_cfg_get(data_cfg, "enhanced_data_root_dir", _cfg_get(data_cfg, "data_root_dir", ""))))
    if not enhanced_root.is_dir():
        raise FileNotFoundError(f"enhanced_data_root_dir missing: {enhanced_root}")

    datasets = []
    for spec in ACTIONFOLLOWING_NAMED_MIXTURES[data_mix]():
        dataset = ActionFollowingSingleDataset(
            spec, clean_root=clean_root, enhanced_root=enhanced_root, data_cfg=data_cfg
        )
        datasets.append(dataset)
        logger.info(
            "ActionFollowingData dataset: %s len=%s value_gt=%s",
            spec.rel_path,
            len(dataset),
            spec.value_gt,
        )
    mixture = ActionFollowingMixtureDataset(datasets, seed=seed)
    logger.info("ActionFollowingData family effective counts: %s", mixture.family_effective_counts)
    logger.info("ActionFollowingData family probabilities: %s", mixture.family_probabilities)
    return mixture


def make_actionfollowing_collate_fn(data_cfg: Any):
    return _make_padding_collate_fn(
        action_dim=int(
            _cfg_get(
                data_cfg, "action_dim", 20 if str(_cfg_get(data_cfg, "backend", "")).lower() == "lerobot_rot6d" else 14
            )
        ),
        action_horizon=int(_cfg_get(data_cfg, "n_action_steps", 32)),
        state_dim=int(_cfg_get(data_cfg, "state_dim", _cfg_get(data_cfg, "action_dim", 20))),
        state_horizon=int(_cfg_get(data_cfg, "n_future_steps", _cfg_get(data_cfg, "n_action_steps", 32))),
    )
