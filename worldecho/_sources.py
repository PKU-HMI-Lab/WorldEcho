from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import h5py
import numpy as np

from worldecho.records import ChunkRecord
from worldecho._video import VideoInfo, read_video_rgb


# Source resolution contract:
# - When metadata source is absent, use top-level action_path / gt_video_path.
# - When metadata source is present, it is authoritative and must include every
#   field required by its type.
def load_chunk_action(
    chunk: ChunkRecord,
    *,
    frames: int,
    action_dim: int,
) -> np.ndarray:
    if "action_source" not in chunk.metadata:
        action = np.load(chunk.action_path).astype(np.float32)
    else:
        action = load_action_source(chunk.metadata["action_source"])

    if action.shape != (frames, action_dim):
        raise ValueError(f"expected action shape {(frames, action_dim)}, got {action.shape}")
    return action.astype(np.float32)


def load_chunk_gt_video_rgb(chunk: ChunkRecord) -> tuple[np.ndarray, VideoInfo]:
    if "gt_video_source" not in chunk.metadata:
        return read_video_rgb(chunk.gt_video_path)

    return load_gt_video_source(chunk.metadata["gt_video_source"])


def load_action_source(source: dict) -> np.ndarray:
    source_type = str(source["type"])
    if source_type == "npy":
        return load_npy_window(
            Path(source["path"]),
            start_frame=int(source["start_frame"]),
            frames=int(source["frames"]),
        )
    if source_type == "hdf5":
        return load_hdf5_window(
            Path(source["path"]),
            key=str(source["key"]),
            start_frame=int(source["start_frame"]),
            frames=int(source["frames"]),
        )
    if source_type == "lerobot_parquet":
        return load_lerobot_parquet_window(
            Path(source["path"]),
            episode_index=int(source["episode_index"]),
            start_frame=int(source["start_frame"]),
            frames=int(source["frames"]),
            column=str(source.get("column", "action")),
        )
    raise ValueError(f"Unsupported action source type: {source_type}")


def load_gt_video_source(source: dict) -> tuple[np.ndarray, VideoInfo]:
    source_type = str(source["type"])
    if source_type == "video":
        return load_video_window(source)
    if source_type == "hdf5_camera":
        return load_hdf5_camera_source(source)
    raise ValueError(f"Unsupported GT video source type: {source_type}")


def load_video_window(source: dict) -> tuple[np.ndarray, VideoInfo]:
    frames, info = read_video_rgb(
        source["path"],
        max_frames=int(source["frames"]),
        start_frame=int(source["start_frame"]),
        **({"preserve_frames": True} if source.get("preserve_frames") is True else {}),
    )
    width = int(source.get("width", info.width))
    height = int(source.get("height", info.height))
    fps = float(source.get("fps", info.fps))
    if info.width != width or info.height != height:
        frames = np.stack(
            [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in frames],
            axis=0,
        )
    return frames, VideoInfo(
        width=width,
        height=height,
        frames=int(frames.shape[0]),
        fps=fps,
        duration=float(frames.shape[0]) / fps,
    )


def load_hdf5_camera_source(source: dict) -> tuple[np.ndarray, VideoInfo]:
    return load_hdf5_camera_frames(
        Path(source["path"]),
        camera_key=str(source["camera_key"]),
        start_frame=int(source["start_frame"]),
        frames=int(source["frames"]),
        width=int(source["width"]),
        height=int(source["height"]),
        fps=float(source["fps"]),
        color_mode=resolve_hdf5_camera_color_mode(source.get("color_mode")),
    )


def load_npy_window(path: Path, *, start_frame: int, frames: int) -> np.ndarray:
    array = np.load(path).astype(np.float32)
    return array[start_frame : start_frame + frames]


def load_hdf5_window(path: Path, *, key: str, start_frame: int, frames: int) -> np.ndarray:
    with h5py.File(path, "r") as root:
        return root[key][start_frame : start_frame + frames].astype(np.float32)


def load_lerobot_parquet_window(
    path: Path,
    *,
    episode_index: int,
    start_frame: int,
    frames: int,
    column: str = "action",
) -> np.ndarray:
    df = load_lerobot_parquet_table(str(path), column)
    episode = df[df["episode_index"] == episode_index]
    window = episode[
        (episode["frame_index"] >= start_frame) & (episode["frame_index"] < start_frame + frames)
    ].sort_values("frame_index")
    expected = list(range(start_frame, start_frame + frames))
    actual = [int(value) for value in window["frame_index"].tolist()]
    if actual != expected:
        raise ValueError(
            f"expected contiguous LeRobot frames {expected[0]}..{expected[-1]} "
            f"for episode {episode_index}, got {actual[:3]}...{actual[-3:]} "
            f"from {path}"
        )
    return np.stack([np.asarray(value, dtype=np.float32) for value in window[column]], axis=0)


@lru_cache(maxsize=16)
def load_lerobot_parquet_table(path: str, column: str):
    import pandas as pd

    return pd.read_parquet(path, columns=["episode_index", "frame_index", column])


def load_hdf5_camera_frames(
    path: Path,
    *,
    camera_key: str,
    start_frame: int,
    frames: int,
    width: int,
    height: int,
    fps: float,
    color_mode: str,
) -> tuple[np.ndarray, VideoInfo]:
    color_mode = resolve_hdf5_camera_color_mode(color_mode)
    with h5py.File(path, "r") as root:
        dataset = root[camera_key]
        pixels = [
            decode_robotwin_rgb_jpeg(
                bytes(dataset[index]),
                width=width,
                height=height,
                color_mode=color_mode,
            )
            for index in range(start_frame, start_frame + frames)
        ]
    video = np.stack(pixels, axis=0)
    return video, VideoInfo(
        width=width,
        height=height,
        frames=frames,
        fps=fps,
        duration=float(frames) / fps,
    )


def decode_robotwin_rgb_jpeg(
    image_bytes: bytes,
    *,
    width: int,
    height: int,
    color_mode: str,
) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise RuntimeError("failed to decode RoboTwin RGB JPEG frame")
    if resolve_hdf5_camera_color_mode(color_mode) == "rgb_no_swap":
        rgb = decoded_bgr
    else:
        rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


def resolve_hdf5_camera_color_mode(color_mode: str | None) -> str:
    """Require an explicit color order for HDF5 camera images."""

    if color_mode in {"opencv_bgr", "bgr_to_rgb"}:
        return "bgr_to_rgb"
    if color_mode in {"rgb_no_swap", "opencv_decoded_rgb"}:
        return "rgb_no_swap"
    raise ValueError(
        "HDF5 camera sources require color_mode='bgr_to_rgb' or 'rgb_no_swap', "
        f"got {color_mode!r}"
    )


def eval_family(chunk: ChunkRecord) -> str:
    if "eval_family" in chunk.metadata:
        return str(chunk.metadata["eval_family"])
    return str(chunk.sampler)
