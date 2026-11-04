"""Public numerical metric functions, sharing the same trajectory implementation."""

from worldecho.evaluation.trajectory import (
    build_ee_trajectory_result,
    compute_trajectory_alignment_result,
    pose_state_distance,
    rotation_geodesic_rad,
)

__all__ = [
    "build_ee_trajectory_result",
    "compute_trajectory_alignment_result",
    "compute_ee_trajectory_accuracy_result",
    "pose_state_distance",
    "rotation_geodesic_rad",
]

# Historical public import.
compute_ee_trajectory_accuracy_result = compute_trajectory_alignment_result
