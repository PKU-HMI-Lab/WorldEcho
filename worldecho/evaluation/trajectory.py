from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PosixPath
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

try:  # NumPy 2 moved numpy.core to numpy._core.
    import numpy._core.multiarray as np_multiarray
except ImportError:  # NumPy 1.x
    import numpy.core.multiarray as np_multiarray

from worldecho.records import ensure_parent_dir
from worldecho._video import VideoInfo, read_video_rgb

DistanceName = Literal["pose_two_arm_mean_dtw", "pose_inverse_dtw"]
MISSING_POINT_3D = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
ARM_NAMES = ("left", "right")


@dataclass(frozen=True)
class EEExtractionConfig:
    extractor_root: str
    checkpoint_path: str
    device: str
    mixed_precision: str
    batch_size: int
    max_frames: int | None
    model_name: str | None
    dinov2_name: str | None
    use_transform: bool
    hf_home: str
    hf_offline: bool


@dataclass(frozen=True)
class EETrajectoryMetricConfig:
    distance: DistanceName
    max_missing_ratio: float
    epsilon: float
    position_weight: float
    rotation_weight_m_per_rad: float


@dataclass(frozen=True)
class EETrajectoryAlignmentConfig:
    extraction: EEExtractionConfig
    metric: EETrajectoryMetricConfig
    save_artifacts_dir: str | None


@dataclass(frozen=True)
class EETrajectoryResult:
    pose: np.ndarray
    xyz: np.ndarray
    rotmat: np.ndarray
    video_info: VideoInfo
    valid_points: int
    total_points: int
    missing_ratio: float
    checkpoint_path: str
    rotation_repr: str
    target_layout: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_info": asdict(self.video_info),
            "valid_points": self.valid_points,
            "total_points": self.total_points,
            "missing_ratio": self.missing_ratio,
            "checkpoint_path": self.checkpoint_path,
            "rotation_repr": self.rotation_repr,
            "target_layout": self.target_layout,
        }


@dataclass(frozen=True)
class ArmTrajectoryAlignmentResult:
    score: float
    avg_dtw_distance: float
    position_avg_dtw_distance_m: float
    rotation_avg_dtw_distance_rad: float
    rotation_avg_dtw_distance_deg: float
    dtw_path_length: int
    invalid_gt: bool
    invalid_prediction: bool
    gt_spatial_extent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EETrajectoryAlignmentResult:
    score: float
    selected_arm: str
    selected_arm_index: int
    arms: dict[str, dict[str, Any]]
    mean_xyz_l2_m: float
    mean_rot_deg: float
    gt: dict[str, Any]
    prediction: dict[str, Any]
    metric: str
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EETrajectoryExtractor:
    def __init__(self, cfg: EEExtractionConfig | dict[str, Any]) -> None:
        self.cfg = _coerce_extraction_config(cfg)
        self.extractor_root = resolve_extractor_root(self.cfg.extractor_root)
        add_extractor_source_dir(self.extractor_root)
        configure_huggingface_cache(self.cfg)

        import torch
        from idm.idm import IDM
        from idm.preprocessor import DinoPreprocessor

        self.torch = torch
        self.device = choose_device(torch, self.cfg.device)
        self.preprocessor = DinoPreprocessor(SimpleNamespace(use_transform=self.cfg.use_transform))
        # The released checkpoint includes NumPy scalar and path metadata.
        with torch.serialization.safe_globals([
            (np_multiarray.scalar, "numpy.core.multiarray.scalar"),
            (np_multiarray.scalar, "numpy._core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
            PosixPath,
        ]):
            self.checkpoint = torch.load(
                self.cfg.checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        checkpoint_args = self.checkpoint["args"]
        model_name = (
            self.cfg.model_name
            if self.cfg.model_name is not None
            else checkpoint_args["model_name"]
        )
        dinov2_name = (
            self.cfg.dinov2_name
            if self.cfg.dinov2_name is not None
            else checkpoint_args["dinov2_name"]
        )
        dinov2_name = resolve_offline_hf_model_path(str(dinov2_name), self.cfg)
        self.rotation_repr = str(self.checkpoint["rotation_repr"])
        self.target_layout = [str(item) for item in self.checkpoint["target_layout"]]
        net = IDM(
            model_name=model_name,
            dinov2_name=dinov2_name,
            freeze_dinov2=checkpoint_args["freeze_dinov2"],
            output_dim=len(self.target_layout),
        )
        net.load_state_dict(self.checkpoint["model_state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net

    def extract_video(
        self,
        video_path: str | Path,
        artifact_dir: str | Path | None = None,
    ) -> EETrajectoryResult:
        frames, info = read_video_rgb(video_path, max_frames=self.cfg.max_frames)
        return self.extract_frames(frames, info, artifact_dir)

    def extract_frames(
        self,
        frames_rgb: np.ndarray,
        video_info: VideoInfo,
        artifact_dir: str | Path | None = None,
    ) -> EETrajectoryResult:
        frames = frames_rgb
        info = video_info
        if self.cfg.max_frames is not None:
            frames = frames[: self.cfg.max_frames]
            info = VideoInfo(
                width=video_info.width,
                height=video_info.height,
                frames=len(frames),
                fps=video_info.fps,
                duration=video_info.duration,
            )
        encoded = self.predict_frames(frames)
        pose, rotmat = decode_model_output(encoded, self.rotation_repr)
        xyz = pose_to_xyz(pose)
        result = build_ee_trajectory_result(
            pose=pose,
            xyz=xyz,
            rotmat=rotmat,
            video_info=VideoInfo(
                width=info.width,
                height=info.height,
                frames=len(frames),
                fps=info.fps,
                duration=info.duration,
            ),
            checkpoint_path=self.cfg.checkpoint_path,
            rotation_repr=self.rotation_repr,
            target_layout=self.target_layout,
        )
        if artifact_dir is not None:
            save_ee_trajectory_artifacts(Path(artifact_dir), result)
        return result

    def predict_frames(self, frames_rgb: np.ndarray) -> np.ndarray:
        if self.cfg.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.cfg.batch_size}")

        from PIL import Image

        batches = []
        for start in range(0, len(frames_rgb), self.cfg.batch_size):
            batch_frames = frames_rgb[start : start + self.cfg.batch_size]
            images = [Image.fromarray(frame) for frame in batch_frames]
            batch = self.preprocessor.process_batch(images).to(self.device, non_blocking=True)
            enabled = self.cfg.mixed_precision != "no" and self.device.type == "cuda"
            with self.torch.inference_mode():
                with self.torch.autocast(
                    device_type=self.device.type,
                    dtype=autocast_dtype(self.torch, self.cfg.mixed_precision),
                    enabled=enabled,
                ):
                    pred = self.net(batch)
            batches.append(pred.detach().float().cpu().numpy())
        return np.concatenate(batches, axis=0).astype(np.float32)


def compute_video_trajectory_alignment(
    gt_video_path: str | Path,
    prediction_video_path: str | Path,
    cfg: EETrajectoryAlignmentConfig | dict[str, Any],
    extractor: EETrajectoryExtractor,
    chunk_id: str | None = None,
) -> EETrajectoryAlignmentResult:
    parsed_cfg = _coerce_config(cfg)
    artifact_dir = _artifact_base_dir(parsed_cfg.save_artifacts_dir, chunk_id)

    gt = extractor.extract_video(
        gt_video_path,
        artifact_dir / "gt" if artifact_dir else None,
    )
    pred = extractor.extract_video(
        prediction_video_path,
        artifact_dir / "prediction" if artifact_dir else None,
    )
    return compute_trajectory_alignment_result(
        gt=gt,
        pred=pred,
        parsed_cfg=parsed_cfg,
        artifact_dir=artifact_dir,
    )


def compute_video_trajectory_alignment_from_frames(
    gt_frames_rgb: np.ndarray,
    gt_video_info: VideoInfo,
    prediction_video_path: str | Path,
    cfg: EETrajectoryAlignmentConfig | dict[str, Any],
    extractor: EETrajectoryExtractor,
    chunk_id: str | None = None,
) -> EETrajectoryAlignmentResult:
    parsed_cfg = _coerce_config(cfg)
    artifact_dir = _artifact_base_dir(parsed_cfg.save_artifacts_dir, chunk_id)

    gt = extractor.extract_frames(
        gt_frames_rgb,
        gt_video_info,
        artifact_dir / "gt" if artifact_dir else None,
    )
    pred = extractor.extract_video(
        prediction_video_path,
        artifact_dir / "prediction" if artifact_dir else None,
    )
    return compute_trajectory_alignment_result(
        gt=gt,
        pred=pred,
        parsed_cfg=parsed_cfg,
        artifact_dir=artifact_dir,
    )


def compute_video_trajectory_alignment_from_cached_gt(
    gt: EETrajectoryResult,
    prediction_video_path: str | Path,
    cfg: EETrajectoryAlignmentConfig | dict[str, Any],
    extractor: EETrajectoryExtractor,
    chunk_id: str | None = None,
) -> EETrajectoryAlignmentResult:
    """Evaluate a prediction against a protocol-frozen AnyPos GT result."""

    parsed_cfg = _coerce_config(cfg)
    artifact_dir = _artifact_base_dir(parsed_cfg.save_artifacts_dir, chunk_id)
    if artifact_dir is not None:
        save_ee_trajectory_artifacts(artifact_dir / "gt", gt)
    pred = extractor.extract_video(
        prediction_video_path,
        artifact_dir / "prediction" if artifact_dir else None,
    )
    return compute_trajectory_alignment_result(
        gt=gt,
        pred=pred,
        parsed_cfg=parsed_cfg,
        artifact_dir=artifact_dir,
    )


def load_ee_trajectory_result_npz(
    path: str | Path,
    *,
    expected_checkpoint_path: str | Path | None = None,
) -> EETrajectoryResult:
    """Load one immutable AnyPos trajectory cache entry without pickle."""

    cache_path = Path(path)
    with np.load(cache_path, allow_pickle=False) as payload:
        fps = float(payload["video_fps"])
        duration = float(payload["video_duration"])
        result = EETrajectoryResult(
            pose=payload["pose"].astype(np.float32),
            xyz=payload["xyz"].astype(np.float32),
            rotmat=payload["rotmat"].astype(np.float32),
            video_info=VideoInfo(
                width=int(payload["video_width"]),
                height=int(payload["video_height"]),
                frames=int(payload["video_frames"]),
                fps=None if np.isnan(fps) else fps,
                duration=None if np.isnan(duration) else duration,
            ),
            valid_points=int(payload["valid_points"]),
            total_points=int(payload["total_points"]),
            missing_ratio=float(payload["missing_ratio"]),
            checkpoint_path=str(payload["checkpoint_path"].item()),
            rotation_repr=str(payload["rotation_repr"].item()),
            target_layout=[str(item) for item in payload["target_layout"].tolist()],
        )
    if expected_checkpoint_path is not None and result.checkpoint_path != str(
        expected_checkpoint_path
    ):
        raise ValueError(
            f"GT cache checkpoint mismatch for {cache_path}: "
            f"{result.checkpoint_path} != {expected_checkpoint_path}"
        )
    return result


def compute_trajectory_alignment_result(
    *,
    gt: EETrajectoryResult,
    pred: EETrajectoryResult,
    parsed_cfg: EETrajectoryAlignmentConfig,
    artifact_dir: Path | None = None,
) -> EETrajectoryAlignmentResult:
    metric_distance = canonical_metric_distance(parsed_cfg.metric.distance)
    if metric_distance != "pose_two_arm_mean_dtw":
        raise ValueError(f"Unsupported EE trajectory distance: {parsed_cfg.metric.distance}")

    filled_gt_xyz, invalid_gt = trajectory_interpolate_fill(
        gt.xyz,
        max_missing_ratio=parsed_cfg.metric.max_missing_ratio,
    )
    filled_pred_xyz, invalid_pred = trajectory_interpolate_fill(
        pred.xyz,
        max_missing_ratio=parsed_cfg.metric.max_missing_ratio,
    )
    selected_arm_index = select_farthest_trajectory_index(filled_gt_xyz, invalid_gt)
    arms = {}
    for arm_index, arm_name in enumerate(ARM_NAMES):
        arms[arm_name] = compute_arm_pose_dtw_distance(
            prediction_xyz=filled_pred_xyz[:, arm_index],
            prediction_rotmat=pred.rotmat[:, arm_index],
            gt_xyz=filled_gt_xyz[:, arm_index],
            gt_rotmat=gt.rotmat[:, arm_index],
            invalid_prediction=invalid_pred[arm_index],
            invalid_gt=invalid_gt[arm_index],
            position_weight=parsed_cfg.metric.position_weight,
            rotation_weight_m_per_rad=parsed_cfg.metric.rotation_weight_m_per_rad,
        ).to_dict()

    score = mean_valid_arm_distance(arms)
    mean_xyz_l2_m = mean_framewise_xyz_l2(pred.xyz, gt.xyz)
    mean_rot_deg = mean_framewise_rotation_deg(pred.rotmat, gt.rotmat)
    result = EETrajectoryAlignmentResult(
        score=score,
        selected_arm=ARM_NAMES[selected_arm_index],
        selected_arm_index=selected_arm_index,
        arms=arms,
        mean_xyz_l2_m=mean_xyz_l2_m,
        mean_rot_deg=mean_rot_deg,
        gt=gt.to_dict() | {"invalid_arms": invalid_gt},
        prediction=pred.to_dict() | {"invalid_arms": invalid_pred},
        metric=metric_distance,
    )

    if artifact_dir:
        save_ee_trajectory_metric_artifacts(artifact_dir, result)
    return result


def build_skipped_trajectory_alignment(reason: str) -> dict[str, Any]:
    return {
        "skipped": True,
        "reason": reason,
        "score": 0.0,
        "selected_arm": None,
        "selected_arm_index": None,
        "arms": {},
        "mean_xyz_l2_m": 0.0,
        "mean_rot_deg": 0.0,
        "metric": "pose_two_arm_mean_dtw",
    }


def build_ee_trajectory_result(
    pose: np.ndarray,
    xyz: np.ndarray,
    rotmat: np.ndarray,
    video_info: VideoInfo,
    checkpoint_path: str,
    rotation_repr: str,
    target_layout: list[str],
) -> EETrajectoryResult:
    valid_mask = valid_points_mask(xyz.reshape(-1, 3))
    valid_points = int(valid_mask.sum())
    total_points = int(valid_mask.size)
    missing_ratio = 1.0 - valid_points / total_points if total_points else 1.0
    return EETrajectoryResult(
        pose=pose.astype(np.float32),
        xyz=xyz.astype(np.float32),
        rotmat=rotmat.astype(np.float32),
        video_info=video_info,
        valid_points=valid_points,
        total_points=total_points,
        missing_ratio=float(missing_ratio),
        checkpoint_path=checkpoint_path,
        rotation_repr=rotation_repr,
        target_layout=target_layout,
    )


def decode_model_output(pred: np.ndarray, rotation_repr: str) -> tuple[np.ndarray, np.ndarray]:
    if rotation_repr == "euler":
        pose = pred.astype(np.float32)
        rotmat = pose_to_rotmat(pose)
        return pose, rotmat
    if rotation_repr == "rot6d":
        left_matrix = rotation_6d_to_matrix_np(pred[:, 3:9])
        right_matrix = rotation_6d_to_matrix_np(pred[:, 13:19])
        left_euler = matrix_to_euler_xyz(left_matrix)
        right_euler = matrix_to_euler_xyz(right_matrix)
        pose = np.concatenate(
            [
                pred[:, 0:3],
                left_euler,
                pred[:, 9:10],
                pred[:, 10:13],
                right_euler,
                pred[:, 19:20],
            ],
            axis=1,
        ).astype(np.float32)
        rotmat = np.stack([left_matrix, right_matrix], axis=1).astype(np.float32)
        return pose, rotmat
    raise ValueError(f"unsupported rotation_repr: {rotation_repr}")


def pose_to_xyz(pose: np.ndarray) -> np.ndarray:
    left = pose[:, 0:3]
    right = pose[:, 7:10]
    return np.stack([left, right], axis=1).astype(np.float32)


def pose_to_rotmat(pose: np.ndarray) -> np.ndarray:
    left = euler_xyz_to_matrix_np(pose[:, 3:6])
    right = euler_xyz_to_matrix_np(pose[:, 10:13])
    return np.stack([left, right], axis=1).astype(np.float32)


def rotation_6d_to_matrix_np(rotation_6d: np.ndarray) -> np.ndarray:
    a1 = rotation_6d[:, 0:3]
    a2 = rotation_6d[:, 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-6)
    b2_raw = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = b2_raw / np.maximum(np.linalg.norm(b2_raw, axis=1, keepdims=True), 1e-6)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def euler_xyz_to_matrix_np(euler: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", euler).as_matrix().astype(np.float32)


def matrix_to_euler_xyz(matrix: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(matrix).as_euler("xyz").astype(np.float32)


def trajectory_interpolate_fill(
    trajectory: np.ndarray,
    max_missing_ratio: float,
) -> tuple[np.ndarray, list[bool]]:
    filled = []
    invalid = []
    for arm_index in range(trajectory.shape[1]):
        arm, arm_invalid = one_trajectory_interpolate_fill(
            trajectory[:, arm_index],
            max_missing_ratio=max_missing_ratio,
        )
        filled.append(arm)
        invalid.append(arm_invalid)
    return np.stack(filled, axis=1).astype(np.float32), invalid


def one_trajectory_interpolate_fill(
    trajectory: np.ndarray,
    max_missing_ratio: float,
) -> tuple[np.ndarray, bool]:
    data = np.asarray(trajectory, dtype=np.float32).copy()
    valid = valid_points_mask(data)
    if len(data) == 0:
        return data, True

    missing_ratio = 1.0 - float(valid.mean())
    if missing_ratio > max_missing_ratio:
        return data, True

    valid_indices = np.where(valid)[0]
    if len(valid_indices) == 0:
        return data, True

    missing_indices = np.where(~valid)[0]
    if len(missing_indices) == 0:
        return data, False

    first_valid = valid_indices[0]
    last_valid = valid_indices[-1]
    data[:first_valid] = data[first_valid]
    data[last_valid + 1 :] = data[last_valid]

    valid = valid_points_mask(data)
    missing_indices = np.where(~valid)[0]
    if len(missing_indices) == 0:
        return data, False

    previous_valid = np.full(len(data), -1, dtype=np.int64)
    next_valid = np.full(len(data), len(data), dtype=np.int64)
    last = -1
    for index in range(len(data)):
        if valid[index]:
            last = index
        previous_valid[index] = last

    last = len(data)
    for index in range(len(data) - 1, -1, -1):
        if valid[index]:
            last = index
        next_valid[index] = last

    for index in missing_indices:
        prev_index = previous_valid[index]
        next_index = next_valid[index]
        if prev_index < 0 or next_index >= len(data):
            continue
        alpha = (index - prev_index) / float(next_index - prev_index)
        data[index] = (1.0 - alpha) * data[prev_index] + alpha * data[next_index]

    return data, False


def valid_points_mask(points: np.ndarray) -> np.ndarray:
    data = np.asarray(points, dtype=np.float32)
    finite = np.all(np.isfinite(data), axis=1)
    not_missing = np.any(data != MISSING_POINT_3D, axis=1)
    return finite & not_missing


def select_farthest_trajectory_index(
    traj_gt: np.ndarray,
    invalid_gt_arms: list[bool],
) -> int:
    distances = []
    indices = []
    for arm_index in range(traj_gt.shape[1]):
        if invalid_gt_arms[arm_index]:
            continue
        distances.append(farthest_distance(traj_gt[:, arm_index]))
        indices.append(arm_index)
    if not distances:
        return 0
    return indices[int(np.argmax(np.asarray(distances, dtype=np.float32)))]


def farthest_distance(points: np.ndarray) -> float:
    unique = np.unique(np.asarray(points, dtype=np.float32), axis=0)
    if len(unique) < 2:
        return 0.0
    diff = unique[:, None, :] - unique[None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    return float(distances.max())


def compute_arm_pose_dtw_distance(
    prediction_xyz: np.ndarray,
    prediction_rotmat: np.ndarray,
    gt_xyz: np.ndarray,
    gt_rotmat: np.ndarray,
    invalid_prediction: bool,
    invalid_gt: bool,
    position_weight: float,
    rotation_weight_m_per_rad: float,
) -> ArmTrajectoryAlignmentResult:
    extent = farthest_distance(gt_xyz)
    if invalid_prediction or invalid_gt:
        return ArmTrajectoryAlignmentResult(
            score=math.inf,
            avg_dtw_distance=math.inf,
            position_avg_dtw_distance_m=math.inf,
            rotation_avg_dtw_distance_rad=math.inf,
            rotation_avg_dtw_distance_deg=math.inf,
            dtw_path_length=0,
            invalid_gt=invalid_gt,
            invalid_prediction=invalid_prediction,
            gt_spatial_extent=extent,
        )

    from fastdtw import fastdtw

    prediction_pose = build_pose_dtw_states(prediction_xyz, prediction_rotmat)
    gt_pose = build_pose_dtw_states(gt_xyz, gt_rotmat)
    distance, path = fastdtw(
        prediction_pose,
        gt_pose,
        dist=lambda pred_state, gt_state: pose_state_distance(
            pred_state,
            gt_state,
            position_weight=position_weight,
            rotation_weight_m_per_rad=rotation_weight_m_per_rad,
        ),
    )
    path_length = len(path)
    if path_length == 0:
        return ArmTrajectoryAlignmentResult(
            score=math.inf,
            avg_dtw_distance=math.inf,
            position_avg_dtw_distance_m=math.inf,
            rotation_avg_dtw_distance_rad=math.inf,
            rotation_avg_dtw_distance_deg=math.inf,
            dtw_path_length=0,
            invalid_gt=invalid_gt,
            invalid_prediction=invalid_prediction,
            gt_spatial_extent=extent,
        )
    avg_distance = float(distance / path_length)
    position_avg, rotation_avg_rad = average_pose_dtw_components(prediction_pose, gt_pose, path)
    return ArmTrajectoryAlignmentResult(
        score=avg_distance,
        avg_dtw_distance=avg_distance,
        position_avg_dtw_distance_m=position_avg,
        rotation_avg_dtw_distance_rad=rotation_avg_rad,
        rotation_avg_dtw_distance_deg=float(np.degrees(rotation_avg_rad)),
        dtw_path_length=path_length,
        invalid_gt=invalid_gt,
        invalid_prediction=invalid_prediction,
        gt_spatial_extent=extent,
    )


def mean_valid_arm_distance(arms: dict[str, dict[str, Any]]) -> float:
    distances = [
        float(arm["avg_dtw_distance"])
        for arm in arms.values()
        if np.isfinite(float(arm["avg_dtw_distance"]))
    ]
    if not distances:
        return math.inf
    return float(np.mean(distances))


def canonical_metric_distance(distance: str) -> str:
    if distance == "pose_inverse_dtw":
        return "pose_two_arm_mean_dtw"
    return distance


def build_pose_dtw_states(xyz: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(xyz, dtype=np.float32),
            np.asarray(rotmat, dtype=np.float32).reshape(len(rotmat), 9),
        ],
        axis=1,
    )


def pose_state_distance(
    prediction: np.ndarray,
    gt: np.ndarray,
    position_weight: float,
    rotation_weight_m_per_rad: float,
) -> float:
    position_distance = float(np.linalg.norm(prediction[:3] - gt[:3]))
    rotation_distance = rotation_geodesic_rad(
        prediction[3:].reshape(3, 3),
        gt[3:].reshape(3, 3),
    )
    return float(
        math.sqrt(
            (position_weight * position_distance) ** 2
            + (rotation_weight_m_per_rad * rotation_distance) ** 2
        )
    )


def average_pose_dtw_components(
    prediction: np.ndarray,
    gt: np.ndarray,
    path: list[tuple[int, int]],
) -> tuple[float, float]:
    position_distances = []
    rotation_distances = []
    for pred_index, gt_index in path:
        position_distances.append(
            float(np.linalg.norm(prediction[pred_index, :3] - gt[gt_index, :3]))
        )
        rotation_distances.append(
            rotation_geodesic_rad(
                prediction[pred_index, 3:].reshape(3, 3),
                gt[gt_index, 3:].reshape(3, 3),
            )
        )
    return float(np.mean(position_distances)), float(np.mean(rotation_distances))


def _rotation_geodesic_angles(prediction: np.ndarray, gt: np.ndarray) -> np.ndarray:
    # atan2 is equivalent to acos on SO(3) and stable around zero and pi.
    prediction = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    relative = np.swapaxes(prediction, -1, -2) @ gt
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    skew = np.stack(
        [
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ],
        axis=-1,
    )
    sine = 0.5 * np.linalg.norm(skew, axis=-1)
    return np.arctan2(sine, cosine)


def rotation_geodesic_rad(prediction: np.ndarray, gt: np.ndarray) -> float:
    return float(_rotation_geodesic_angles(prediction, gt))


def mean_framewise_xyz_l2(prediction: np.ndarray, gt: np.ndarray) -> float:
    frames = min(len(prediction), len(gt))
    if frames == 0:
        return math.inf
    error = np.linalg.norm(prediction[:frames] - gt[:frames], axis=-1)
    return float(error.mean())


def mean_framewise_rotation_deg(prediction: np.ndarray, gt: np.ndarray) -> float:
    frames = min(len(prediction), len(gt))
    if frames == 0:
        return math.inf
    radians = _rotation_geodesic_angles(prediction[:frames], gt[:frames])
    return float(np.degrees(radians).mean())


def save_ee_trajectory_artifacts(
    output_dir: Path,
    result: EETrajectoryResult,
) -> None:
    ensure_parent_dir(output_dir / "summary.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "traj_ee_pose.npy", result.pose.astype(np.float32))
    np.save(output_dir / "traj_ee_xyz.npy", result.xyz.astype(np.float32))
    np.save(output_dir / "traj_ee_rotmat.npy", result.rotmat.astype(np.float32))
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=True)


def save_ee_trajectory_metric_artifacts(
    output_dir: Path,
    result: EETrajectoryAlignmentResult,
) -> None:
    ensure_parent_dir(output_dir / "result.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=True)


def resolve_extractor_root(extractor_root: str) -> Path:
    if extractor_root == "builtin:anypos":
        from worldecho._vendor.anypos import source_root

        return source_root()
    path = Path(extractor_root)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def add_extractor_source_dir(extractor_root: Path) -> None:
    loaded = sys.modules.get("idm")
    if loaded is not None:
        filename = getattr(loaded, "__file__", None)
        if filename is None or extractor_root.resolve() not in Path(filename).resolve().parents:
            raise RuntimeError("AnyPos module is already loaded from a different source directory")
    if str(extractor_root) not in sys.path:
        sys.path.insert(0, str(extractor_root))


def configure_huggingface_cache(cfg: EEExtractionConfig) -> None:
    os.environ["HF_HOME"] = cfg.hf_home
    os.environ["HF_HUB_CACHE"] = str(Path(cfg.hf_home) / "hub")
    if cfg.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"


def resolve_offline_hf_model_path(model_name: str, cfg: EEExtractionConfig) -> str:
    if not cfg.hf_offline:
        return model_name

    model_path = Path(model_name)
    if model_path.exists():
        return str(model_path)
    if "/" not in model_name:
        return model_name

    repo_cache = Path(cfg.hf_home) / "hub" / f"models--{model_name.replace('/', '--')}"
    ref_path = repo_cache / "refs" / "main"
    if ref_path.exists():
        revision = ref_path.read_text(encoding="utf-8").strip()
        snapshot_path = repo_cache / "snapshots" / revision
        if (snapshot_path / "config.json").exists():
            return str(snapshot_path)

    snapshots_dir = repo_cache / "snapshots"
    if snapshots_dir.exists():
        for snapshot_path in sorted(snapshots_dir.iterdir()):
            if (snapshot_path / "config.json").exists():
                return str(snapshot_path)

    return model_name


def choose_device(torch_module, device_name: str):
    if device_name == "auto":
        return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    return torch_module.device(device_name)


def autocast_dtype(torch_module, mixed_precision: str):
    if mixed_precision == "bf16":
        return torch_module.bfloat16
    if mixed_precision == "fp16":
        return torch_module.float16
    if mixed_precision == "no":
        return torch_module.float32
    raise ValueError(f"unsupported mixed_precision: {mixed_precision}")


def _artifact_base_dir(save_artifacts_dir: str | None, chunk_id: str | None) -> Path | None:
    if not save_artifacts_dir:
        return None
    base_dir = Path(save_artifacts_dir)
    if chunk_id:
        base_dir = base_dir / chunk_id
    return base_dir


def _coerce_config(
    cfg: EETrajectoryAlignmentConfig | dict[str, Any],
) -> EETrajectoryAlignmentConfig:
    if isinstance(cfg, EETrajectoryAlignmentConfig):
        return cfg
    return EETrajectoryAlignmentConfig(
        extraction=_coerce_extraction_config(cfg["extraction"]),
        metric=_coerce_metric_config(cfg["metric"]),
        save_artifacts_dir=cfg["save_artifacts_dir"],
    )


def _coerce_extraction_config(
    cfg: EEExtractionConfig | dict[str, Any],
) -> EEExtractionConfig:
    if isinstance(cfg, EEExtractionConfig):
        return cfg
    values = {field.name: cfg[field.name] for field in fields(EEExtractionConfig)}
    return EEExtractionConfig(**values)


def _coerce_metric_config(
    cfg: EETrajectoryMetricConfig | dict[str, Any],
) -> EETrajectoryMetricConfig:
    if isinstance(cfg, EETrajectoryMetricConfig):
        if cfg.distance == "pose_inverse_dtw":
            return EETrajectoryMetricConfig(
                distance="pose_two_arm_mean_dtw",
                max_missing_ratio=cfg.max_missing_ratio,
                epsilon=cfg.epsilon,
                position_weight=cfg.position_weight,
                rotation_weight_m_per_rad=cfg.rotation_weight_m_per_rad,
            )
        return cfg
    values = {field.name: cfg[field.name] for field in fields(EETrajectoryMetricConfig)}
    values["distance"] = canonical_metric_distance(str(values["distance"]))
    return EETrajectoryMetricConfig(**values)


# Import aliases for existing evaluation scripts; calculations are shared.
EETrajectoryAccuracyConfig = EETrajectoryAlignmentConfig
EETrajectoryAccuracyResult = EETrajectoryAlignmentResult
ArmTrajectoryAccuracyResult = ArmTrajectoryAlignmentResult
compute_ee_trajectory_accuracy_result = compute_trajectory_alignment_result
compute_video_ee_trajectory_accuracy = compute_video_trajectory_alignment
compute_video_ee_trajectory_accuracy_from_frames = compute_video_trajectory_alignment_from_frames
compute_video_ee_trajectory_accuracy_from_cached_gt = (
    compute_video_trajectory_alignment_from_cached_gt
)
build_skipped_ee_trajectory_accuracy = build_skipped_trajectory_alignment
