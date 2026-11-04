# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
from collections import OrderedDict
from threading import Lock
import warnings

import av
import cv2
import numpy as np

import torch  # isort: skip
import torchvision  # isort: skip

# Import decord with graceful fallback
try:
    import decord

    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

try:
    import torchcodec

    TORCHCODEC_AVAILABLE = True
except (ImportError, RuntimeError):
    TORCHCODEC_AVAILABLE = False


warnings.filterwarnings(
    "ignore",
    message=r"The video decoding and encoding capabilities of torchvision are deprecated.*",
    category=UserWarning,
    module=r"torchvision\.io\._video_deprecation_warning",
)

_VIDEO_READER_CACHE_LOCK = Lock()
_DECORD_VIDEO_READERS: OrderedDict[tuple[str, tuple[tuple[str, str], ...]], "decord.VideoReader"] = OrderedDict()
_DECORD_FRAME_TIMESTAMPS: OrderedDict[tuple[str, tuple[tuple[str, str], ...]], np.ndarray] = OrderedDict()
_TORCHVISION_VIDEO_READERS: OrderedDict[str, torchvision.io.VideoReader] = OrderedDict()


def _video_reader_cache_size() -> int:
    try:
        return int(os.environ.get("STARVLA_VIDEO_READER_CACHE_SIZE", "8"))
    except ValueError:
        return 8


def _trim_decord_cache_unlocked() -> None:
    max_size = _video_reader_cache_size()
    if max_size <= 0:
        _DECORD_VIDEO_READERS.clear()
        _DECORD_FRAME_TIMESTAMPS.clear()
        return
    while len(_DECORD_VIDEO_READERS) > max_size:
        old_key, _ = _DECORD_VIDEO_READERS.popitem(last=False)
        _DECORD_FRAME_TIMESTAMPS.pop(old_key, None)
    for cache_key in list(_DECORD_FRAME_TIMESTAMPS):
        if cache_key not in _DECORD_VIDEO_READERS:
            _DECORD_FRAME_TIMESTAMPS.pop(cache_key, None)


def _trim_torchvision_cache_unlocked() -> None:
    max_size = _video_reader_cache_size()
    if max_size <= 0:
        _TORCHVISION_VIDEO_READERS.clear()
        return
    while len(_TORCHVISION_VIDEO_READERS) > max_size:
        _TORCHVISION_VIDEO_READERS.popitem(last=False)


def _backend_kwargs_key(video_backend_kwargs: dict) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, repr(value)) for key, value in video_backend_kwargs.items()))


def _get_cached_decord_reader(
    video_path: str, video_backend_kwargs: dict
) -> tuple["decord.VideoReader", tuple[tuple[str, str], ...]]:
    cache_key = (os.path.abspath(video_path), _backend_kwargs_key(video_backend_kwargs))
    with _VIDEO_READER_CACHE_LOCK:
        reader = _DECORD_VIDEO_READERS.get(cache_key)
        if reader is None:
            reader = decord.VideoReader(video_path, **video_backend_kwargs)
            _DECORD_VIDEO_READERS[cache_key] = reader
            _trim_decord_cache_unlocked()
        else:
            _DECORD_VIDEO_READERS.move_to_end(cache_key)
    return reader, cache_key


def _get_cached_decord_frame_timestamps(
    cache_key: tuple[str, tuple[tuple[str, str], ...]],
    reader: "decord.VideoReader",
) -> np.ndarray:
    with _VIDEO_READER_CACHE_LOCK:
        frame_ts = _DECORD_FRAME_TIMESTAMPS.get(cache_key)
        if frame_ts is not None:
            _DECORD_FRAME_TIMESTAMPS.move_to_end(cache_key)
            return frame_ts

    frame_ts = reader.get_frame_timestamp(range(len(reader)))

    with _VIDEO_READER_CACHE_LOCK:
        if cache_key in _DECORD_VIDEO_READERS:
            _DECORD_FRAME_TIMESTAMPS[cache_key] = frame_ts
            _DECORD_FRAME_TIMESTAMPS.move_to_end(cache_key)
        _trim_decord_cache_unlocked()
    return frame_ts


def _get_cached_torchvision_reader(video_path: str) -> torchvision.io.VideoReader:
    abs_path = os.path.abspath(video_path)
    with _VIDEO_READER_CACHE_LOCK:
        reader = _TORCHVISION_VIDEO_READERS.get(abs_path)
        if reader is None:
            torchvision.set_video_backend("pyav")
            reader = torchvision.io.VideoReader(video_path, "video")
            _TORCHVISION_VIDEO_READERS[abs_path] = reader
            _trim_torchvision_cache_unlocked()
        else:
            _TORCHVISION_VIDEO_READERS.move_to_end(abs_path)
    return reader


def get_frames_by_indices(
    video_path: str,
    indices: list[int] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    if video_backend == "decord":
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        vr, _ = _get_cached_decord_reader(video_path, video_backend_kwargs)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        return decoder.get_frames_at(indices=indices).data.numpy()
    elif video_backend == "opencv":
        frames = []
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return frames
    elif video_backend == "pyav":
        # Use PyAV directly without torchvision wrapper
        container = None
        try:
            container = av.open(video_path)
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)

            loaded_frames = []

            for target_idx in indices:
                # Convert frame index to timestamp, then to pts
                target_ts = target_idx / fps
                target_pts = int(target_ts / time_base)

                # Seek to the target position
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)

                closest_frame = None
                closest_idx_diff = float("inf")

                for frame in container.decode(video=0):
                    current_ts = float(frame.pts * time_base)
                    current_idx = int(round(current_ts * fps))
                    current_diff = abs(current_idx - target_idx)

                    if current_diff < closest_idx_diff:
                        closest_idx_diff = current_diff
                        closest_frame = frame

                    # If we've passed the target and diff is increasing, stop
                    if current_idx > target_idx and current_diff > closest_idx_diff:
                        break

                    # Stop if we're significantly past the target
                    if current_idx > target_idx + 5:
                        break

                if closest_frame is not None:
                    frame_data = closest_frame.to_ndarray(format="rgb24")
                    loaded_frames.append(frame_data)
                else:
                    raise ValueError(f"Unable to find frame at index {target_idx}")

            frames = np.array(loaded_frames)
            return frames

        finally:
            if container is not None:
                container.close()
    else:
        raise NotImplementedError


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    """Get frames from a video at specified timestamps.
    Args:
        video_path (str): Path to the video file.
        timestamps (list[int] | np.ndarray): Timestamps to retrieve frames for, in seconds.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
    Returns:
        np.ndarray: Frames at the specified timestamps.
    """
    if video_backend == "decord":
        # For some GPUs, AV format data cannot be read
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        vr, cache_key = _get_cached_decord_reader(video_path, video_backend_kwargs)
        # Retrieve the timestamps for each frame in the video
        frame_ts = _get_cached_decord_frame_timestamps(cache_key, vr)
        # Map each requested timestamp to the closest frame index
        # Only take the first element of the frame_ts array which corresponds to start_seconds
        indices = np.abs(frame_ts[:, :1] - timestamps).argmin(axis=0)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        return decoder.get_frames_played_at(seconds=timestamps).data.numpy()
    elif video_backend == "opencv":
        # Open the video file
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        # Retrieve the total number of frames
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Calculate timestamps for each frame
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_ts = np.arange(num_frames) / fps
        frame_ts = frame_ts[:, np.newaxis]  # Reshape to (num_frames, 1) for broadcasting
        # Map each requested timestamp to the closest frame index
        indices = np.abs(frame_ts - timestamps).argmin(axis=0)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return frames
    elif video_backend == "pyav":
        # Use PyAV directly without torchvision wrapper
        container = None
        try:
            container = av.open(video_path)
            stream = container.streams.video[0]

            # Get video properties
            time_base = float(stream.time_base)
            fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)

            loaded_frames = []

            for target_ts in timestamps:
                # Convert timestamp to pts (presentation timestamp)
                target_pts = int(target_ts / time_base)

                # Seek to the target timestamp (seek to keyframe before target)
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)

                closest_frame = None
                closest_ts_diff = float("inf")

                for frame in container.decode(video=0):
                    current_ts = float(frame.pts * time_base)
                    current_diff = abs(current_ts - target_ts)

                    if current_diff < closest_ts_diff:
                        # Release the previous frame
                        if closest_frame is not None:
                            del closest_frame
                        closest_ts_diff = current_diff
                        closest_frame = frame

                    # If we've passed the target and diff is increasing, stop
                    if current_ts > target_ts and current_diff > closest_ts_diff:
                        break

                    # Also stop if we're significantly past the target (optimization)
                    if current_ts > target_ts + 1.0:
                        break

                if closest_frame is not None:
                    frame_data = closest_frame.to_ndarray(format="rgb24")
                    loaded_frames.append(frame_data)
                    del closest_frame
                else:
                    raise ValueError(f"Unable to find frame at timestamp {target_ts}")

            frames = np.array(loaded_frames)
            return frames

        finally:
            if container is not None:
                container.close()
                container = None

    elif video_backend == "torchvision_av":
        loaded_frames = []
        loaded_ts = []

        reader = None
        try:
            reader = torchvision.io.VideoReader(video_path, "video")

            for target_ts in timestamps:
                # Reset reader state
                reader.seek(target_ts, keyframes_only=True)

                closest_frame = None
                closest_ts_diff = float("inf")

                for frame in reader:
                    current_ts = frame["pts"]
                    current_diff = abs(current_ts - target_ts)

                    if closest_frame is None:
                        closest_frame = frame

                    if current_diff < closest_ts_diff:
                        # Release the previous frame
                        if closest_frame is not None:
                            del closest_frame
                        closest_ts_diff = current_diff
                        closest_frame = frame
                    else:
                        # The time difference starts to increase, stop searching
                        break

                if closest_frame is not None:
                    frame_data = closest_frame["data"]
                    if isinstance(frame_data, torch.Tensor):
                        frame_data = frame_data.cpu().numpy()
                    loaded_frames.append(frame_data)
                    loaded_ts.append(closest_frame["pts"])

                    # Immediately release frame reference
                    del closest_frame

        finally:
            # Thoroughly clean resources
            if reader is not None:
                if hasattr(reader, "_c"):
                    reader._c = None
                if hasattr(reader, "container"):
                    reader.container.close()
                    reader.container = None

        frames = np.array(loaded_frames)
        return frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError


def get_all_frames(
    video_path: str,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    resize_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Get all frames from a video.
    Args:
        video_path (str): Path to the video file.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
        video_backend_kwargs (dict, optional): Keyword arguments for the video backend.
        resize_size (tuple[int, int], optional): Resize size for the frames. Defaults to None.
    """
    if video_backend == "decord":
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        vr, _ = _get_cached_decord_reader(video_path, video_backend_kwargs)
        frames = vr.get_batch(range(len(vr))).asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        frames = decoder.get_frames_at(indices=range(len(decoder)))
        return frames.data.numpy(), frames.pts_seconds.numpy()
    elif video_backend == "pyav":
        container = av.open(video_path)
        frames = []
        for frame in container.decode(video=0):
            frame = frame.to_ndarray(format="rgb24")
            frames.append(frame)
        frames = np.array(frames)
    elif video_backend == "torchvision_av":
        reader = _get_cached_torchvision_reader(video_path)
        reader.seek(0.0, keyframes_only=True)
        frames = []
        for frame in reader:
            frames.append(frame["data"].numpy())
        frames = np.array(frames)
        frames = frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError(f"Video backend {video_backend} not implemented")
    # resize frames if specified
    if resize_size is not None:
        frames = [cv2.resize(frame, resize_size) for frame in frames]
        frames = np.array(frames)
    return frames
