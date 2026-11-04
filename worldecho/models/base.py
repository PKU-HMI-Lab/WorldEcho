"""The lightweight model contract. No torch or scoring dependencies are imported."""

from __future__ import annotations

import importlib
from typing import Protocol
import numpy as np

from worldecho.records import GeneratedVideo, GenerationRequest


class ACWM(Protocol):
    def load(self, config: dict, device: str) -> None: ...
    def generate(self, request: GenerationRequest) -> GeneratedVideo: ...


def validate_request(request: GenerationRequest) -> None:
    if not isinstance(request, GenerationRequest):
        raise TypeError("generate expects GenerationRequest")
    if not request.initial_images:
        raise ValueError("initial_images must not be empty")
    for name, image in request.initial_images.items():
        if not isinstance(name, str) or not name:
            raise ValueError("camera names must be nonempty strings")
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError("initial images must be uint8 RGB arrays")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ValueError("initial images must have shape H,W,3")
    actions = request.actions
    if (
        not isinstance(actions, np.ndarray)
        or actions.ndim != 2
        or actions.shape != (32, 20)
    ):
        raise ValueError("WorldEcho requires 32 actions with shape (32, 20)")
    if not np.issubdtype(actions.dtype, np.floating) or not np.isfinite(actions).all():
        raise ValueError("actions must be finite floating-point values")
    if not np.isfinite(request.action_fps) or request.action_fps <= 0:
        raise ValueError("action_fps must be finite and positive")
    if (
        not isinstance(request.instruction, str)
        or type(request.seed) is not int
        or request.seed < 0
    ):
        raise ValueError("instruction must be text; seed must be a nonnegative integer")
    if request.initial_state is not None:
        state = request.initial_state
        if (
            not isinstance(state, np.ndarray)
            or state.shape != (20,)
            or not np.isfinite(state).all()
        ):
            raise ValueError("initial_state must be a finite 20D vector or null")


def validate_frame_count(frame_count: int, includes_initial_frame: bool | None = None) -> None:
    if includes_initial_frame is not None and type(includes_initial_frame) is not bool:
        raise ValueError("includes_initial_frame must be boolean")
    expected = (32, 33) if includes_initial_frame is None else (32 + int(includes_initial_frame),)
    if frame_count not in expected:
        raise ValueError(
            f"WorldEcho requires 32 future frames, or 33 including the initial frame "
            f"(includes_initial_frame={includes_initial_frame}, decoded frames={frame_count})"
        )


def validate_video(video: GeneratedVideo, request: GenerationRequest) -> float:
    if not isinstance(video, GeneratedVideo):
        raise TypeError("generate must return GeneratedVideo")
    frames = video.frames
    if not isinstance(frames, np.ndarray) or frames.dtype != np.uint8:
        raise ValueError("video frames must be uint8 RGB arrays")
    if frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape[:3]) < 1:
        raise ValueError("video frames must have shape T,H,W,3")
    times = np.asarray(video.frame_timestamps, dtype=np.float64)
    if times.shape != (len(frames),) or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("one finite timestamp is required per frame, with at least two frames")
    if type(video.includes_initial_frame) is not bool:
        raise ValueError("includes_initial_frame must be boolean")
    validate_frame_count(len(frames), video.includes_initial_frame)
    delta = np.diff(times)
    if (delta <= 0).any() or not np.allclose(delta, delta[0], rtol=1e-6, atol=1e-8):
        raise ValueError(
            "this release requires increasing, uniformly spaced timestamps; no resampling is performed"
        )
    if video.includes_initial_frame:
        if not np.isclose(times[0], 0.0, atol=1e-8, rtol=0):
            raise ValueError("conditioning frame must be at time zero")
    elif times[0] <= 0:
        raise ValueError("future-only video must begin after time zero")
    duration = len(request.actions) / request.action_fps
    if not np.isclose(times[-1], duration, rtol=1e-6, atol=1e-8):
        raise ValueError("video must cover the complete requested action duration")
    expected_times = np.arange(0 if video.includes_initial_frame else 1, 33) / request.action_fps
    if not np.allclose(times, expected_times, rtol=1e-6, atol=1e-8):
        raise ValueError("video timestamps must match the requested action steps")
    return float(1.0 / delta[0])


def load_adapter(settings: dict) -> ACWM:
    module, name = settings["adapter"].split(":", 1)
    cls = getattr(importlib.import_module(module), name)
    model = cls()
    model.load(settings["config"], settings["device"])
    return model
