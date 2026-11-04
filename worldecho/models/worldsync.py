"""WorldSync adapter using the separately installed native inference package."""

from __future__ import annotations

import numpy as np
from worldecho.records import GeneratedVideo, GenerationRequest
from worldecho.models.base import validate_request, validate_video
from worldecho.models._worldsync_helpers import (
    normalize_worldsync_action_from_checkpoint,
    worldsync_video_to_rgb_frames,
)


class WorldSync:
    def load(self, config: dict, device: str) -> None:
        import torch
        from starVLA.model.framework.base_framework import baseframework

        self.config = config
        self.model = baseframework.from_pretrained(config["checkpoint"])
        if type(self.model).__name__ != "WanWorld":
            raise ValueError("WorldSync adapter requires the WanWorld framework")
        if len(config["input_view_keys"]) != 3 or config["output_view_index"] not in range(3):
            raise ValueError("WorldSync requires three explicitly ordered cameras")
        if config["input_view_keys"][config["output_view_index"]] != "cam_high":
            raise ValueError("WorldEcho evaluates the head camera")
        if config["num_steps"] <= 0 or config["width"] <= 0 or config["height"] <= 0:
            raise ValueError("inference steps and image dimensions must be positive")
        if config["use_bf16"]:
            self.model = self.model.to(torch.bfloat16)
        self.model = self.model.to(device).eval()

    def generate(self, request: GenerationRequest) -> GeneratedVideo:
        import cv2
        import torch

        validate_request(request)
        if request.actions.shape != (32, 20):
            raise ValueError("this WorldSync adapter expects 32 actions of 20 dimensions")
        if not np.isclose(request.action_fps, self.config["action_fps"], atol=1e-8):
            raise ValueError("action rate does not match this checkpoint configuration")
        actions, _ = normalize_worldsync_action_from_checkpoint(
            request.actions,
            self.model.norm_stats,
            action_dim=20,
            stats_key=self.config["action_stats_key"],
            binary_threshold=self.config["binary_action_threshold"],
        )
        images = [
            cv2.resize(
                request.initial_images[key],
                (self.config["width"], self.config["height"]),
                interpolation=cv2.INTER_AREA,
            )
            for key in self.config["input_view_keys"]
        ]
        with torch.inference_mode():
            result = self.model.inference(
                [{"lang": request.instruction, "image": images, "action": actions}],
                mode="wm",
                num_steps=self.config["num_steps"],
                seed=request.seed,
            )
        frames = worldsync_video_to_rgb_frames(
            result["video"], output_view_index=self.config["output_view_index"]
        )
        if len(frames) != 33:
            raise ValueError("WorldSync must return the conditioning frame and 32 future frames")
        video = GeneratedVideo(frames, np.arange(33, dtype=np.float64) / request.action_fps, True)
        validate_video(video, request)
        return video
