from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    task: str
    seed: int
    chunk_size: int
    sampler: str
    obs_source: str
    control_mode: str
    lerobot_episode_index: int
    initial_obs_path: str
    action_path: str
    gt_video_path: str
    gt_ee_traj_path: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkRecord":
        return cls(
            chunk_id=data["chunk_id"],
            task=data["task"],
            seed=data["seed"],
            chunk_size=data["chunk_size"],
            sampler=data["sampler"],
            obs_source=data["obs_source"],
            control_mode=data["control_mode"],
            lerobot_episode_index=data["lerobot_episode_index"],
            initial_obs_path=data["initial_obs_path"],
            action_path=data["action_path"],
            gt_video_path=data["gt_video_path"],
            gt_ee_traj_path=data["gt_ee_traj_path"],
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class PredictionRecord:
    chunk_id: str
    wm_name: str
    video_path: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionRecord":
        return cls(
            chunk_id=data["chunk_id"],
            wm_name=data["wm_name"],
            video_path=data["video_path"],
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class MetricRecord:
    chunk_id: str
    wm_name: str
    visual_gate_pass: bool
    raw_pose_ndtw: float
    metrics: dict[str, Any]

    @property
    def ee_trajectory_accuracy(self) -> float:
        """Legacy name for the raw NDTW error (lower is better)."""
        return self.raw_pose_ndtw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricRecord":
        data = dict(data)
        rename_legacy_key(data, "ee_trajectory_accuracy", "raw_pose_ndtw")
        metrics = dict(data["metrics"])
        rename_legacy_key(metrics, "ee_trajectory_accuracy", "trajectory_alignment")
        return cls(
            chunk_id=data["chunk_id"],
            wm_name=data["wm_name"],
            visual_gate_pass=data["visual_gate_pass"],
            raw_pose_ndtw=data["raw_pose_ndtw"],
            metrics=metrics,
        )


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class GenerationRequest:
    """Raw RGB observations and unnormalized dual-arm delta-EE actions."""

    initial_images: dict[str, np.ndarray]
    actions: np.ndarray
    action_fps: float
    instruction: str
    initial_state: np.ndarray | None
    seed: int


@dataclass(frozen=True)
class GeneratedVideo:
    """Native RGB frames for the head camera; no implicit frame interpolation."""

    frames: np.ndarray
    frame_timestamps: np.ndarray
    includes_initial_frame: bool


def rename_legacy_key(data: dict, old: str, new: str) -> None:
    """Read historical names without silently accepting contradictory values."""
    if old in data:
        if new in data and data[new] != data[old]:
            raise ValueError(f"conflicting {old!r} and {new!r}")
        data[new] = data.pop(old)
