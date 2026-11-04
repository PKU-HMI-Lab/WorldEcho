from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    frames: int
    fps: float | None
    duration: float | None


def read_video_rgb(
    video_path: str | Path,
    max_frames: int | None = None,
    start_frame: int = 0,
    *,
    preserve_frames: bool = False,
) -> tuple[np.ndarray, VideoInfo]:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if start_frame < 0:
        raise ValueError(f"start_frame must be non-negative, got {start_frame}")

    info = probe_video(video_path)
    raw_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
    ]
    if start_frame > 0:
        raw_cmd.extend(["-vf", f"select=gte(n\\,{start_frame}),setpts=N/FRAME_RATE/TB"])
    if max_frames is not None:
        raw_cmd.extend(["-frames:v", str(max_frames)])
    if preserve_frames:
        # Disable FFmpeg output synchronization: keep every decoded frame once,
        # including VFR sources. Default remains unchanged for accepted callers.
        raw_cmd.extend(["-vsync", "0"])
    raw_cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

    completed = subprocess.run(raw_cmd, check=True, stdout=subprocess.PIPE)
    frame_size = info.width * info.height * 3
    if frame_size <= 0:
        raise ValueError(f"Invalid video size for {video_path}: {info.width}x{info.height}")
    if len(completed.stdout) % frame_size != 0:
        raise ValueError(
            f"Decoded byte count is not divisible by frame size for {video_path}: "
            f"{len(completed.stdout)} bytes, frame size {frame_size}"
        )

    frame_count = len(completed.stdout) // frame_size
    if frame_count == 0:
        raise ValueError(f"No frames decoded from {video_path}")

    frames = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        (frame_count, info.height, info.width, 3)
    )
    if max_frames is not None:
        info = VideoInfo(
            width=info.width,
            height=info.height,
            frames=frame_count,
            fps=info.fps,
            duration=info.duration,
        )
    return frames, info


def write_video_rgb(frames: np.ndarray, output_path: str | Path, fps: float) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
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
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    subprocess.run(cmd, input=frames.astype(np.uint8).tobytes(), check=True)


def probe_video(video_path: str | Path) -> VideoInfo:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,nb_read_frames,r_frame_rate,duration",
        "-of",
        "json",
        str(video_path),
    ]
    completed = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    streams = json.loads(completed.stdout)["streams"]
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")

    stream = streams[0]
    # Count decoded frames, even when the container advertises a frame count.
    fps = _parse_rate(stream.get("r_frame_rate"))
    duration = _parse_optional_float(stream.get("duration"))
    nb_frames = _parse_optional_int(stream.get("nb_read_frames"))
    if nb_frames is None or nb_frames <= 0:
        raise ValueError(f"Cannot count decoded video frames in {video_path}")

    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        frames=nb_frames or 0,
        fps=fps,
        duration=duration,
    )


def _parse_rate(rate: str | None) -> float | None:
    if not rate or rate == "N/A":
        return None
    if "/" not in rate:
        return _parse_optional_float(rate)
    numerator, denominator = rate.split("/", 1)
    denominator_float = float(denominator)
    if denominator_float == 0:
        return None
    return float(numerator) / denominator_float


def _parse_optional_float(value: Any) -> float | None:
    if value in (None, "N/A"):
        return None
    return float(value)


def _parse_optional_int(value: Any) -> int | None:
    if value in (None, "N/A"):
        return None
    return int(value)
