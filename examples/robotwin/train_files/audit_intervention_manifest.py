#!/usr/bin/env python3
"""Audit a WanWorld paired manifest against the actual Rot6D LeRobot data.

The builder establishes equal observable context in the canonical 14D source.
This audit additionally verifies that every referenced member exists in the
training mirror and that every selected pair remains different after the exact
20D native-Rot6D normalization contract used by WanWorld.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP

ROT6D_SLICES = (slice(3, 9), slice(13, 19))
POSITION_SLICES = (slice(0, 3), slice(10, 13))
GRIPPER_INDICES = (9, 19)
EXPECTED_ROT6D_CONVENTION = "matrix_first_two_columns_colmajor"


def _normalize(array: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    result = np.asarray(array, dtype=np.float32).copy()
    minimum = np.asarray(stats["min"], dtype=np.float32)
    maximum = np.asarray(stats["max"], dtype=np.float32)
    for current_slice in POSITION_SLICES:
        denominator = maximum[current_slice] - minimum[current_slice]
        if np.any(denominator == 0):
            raise ValueError("zero-range position statistic")
        result[..., current_slice] = 2.0 * (result[..., current_slice] - minimum[current_slice]) / denominator - 1.0
    for index in GRIPPER_INDICES:
        result[..., index] = (result[..., index] > 0.5).astype(np.float32)
    return result


def _pad_last(array: np.ndarray, length: int) -> np.ndarray:
    if array.shape[0] >= length:
        return array[:length]
    if array.shape[0] == 0:
        raise ValueError("cannot pad an empty episode")
    padding = np.repeat(array[-1:], length - array.shape[0], axis=0)
    return np.concatenate([array, padding], axis=0)


def _rot6d_error(array: np.ndarray) -> tuple[float, float, float]:
    maximum_norm_first = 0.0
    maximum_norm_second = 0.0
    maximum_dot = 0.0
    for current_slice in ROT6D_SLICES:
        values = array[..., current_slice]
        first = values[..., :3]
        second = values[..., 3:]
        maximum_norm_first = max(
            maximum_norm_first,
            float(np.max(np.abs(np.linalg.norm(first, axis=-1) - 1.0))),
        )
        maximum_norm_second = max(
            maximum_norm_second,
            float(np.max(np.abs(np.linalg.norm(second, axis=-1) - 1.0))),
        )
        maximum_dot = max(
            maximum_dot,
            float(np.max(np.abs(np.sum(first * second, axis=-1)))),
        )
    return maximum_norm_first, maximum_norm_second, maximum_dot


def _read_rel_path(payload: tuple[str, str, list[int], dict, dict]) -> dict:
    data_root, rel_path, requested_ids, action_stats, state_stats = payload
    dataset_dir = Path(data_root) / rel_path
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(info_path)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for feature_name in ("action", "observation.state"):
        feature = info["features"][feature_name]
        if feature.get("shape") != [20]:
            raise ValueError(f"{rel_path}: {feature_name} is not 20D")
        if feature.get("rotation_representation") != "rot6d":
            raise ValueError(f"{rel_path}: {feature_name} is not Rot6D")
        if feature.get("rot6d_convention") != EXPECTED_ROT6D_CONVENTION:
            raise ValueError(f"{rel_path}: unexpected Rot6D convention")

    parquet_paths = sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(dataset_dir / "data")
    frames = pd.concat(
        [
            pd.read_parquet(
                path,
                columns=["episode_index", "frame_index", "action", "observation.state"],
            )
            for path in parquet_paths
        ],
        ignore_index=True,
    )
    requested = set(requested_ids)
    frames = frames[frames["episode_index"].isin(requested)]
    records = {}
    rot6d_errors = [0.0, 0.0, 0.0]
    for episode_index, group in frames.groupby("episode_index", sort=False):
        group = group.sort_values("frame_index")
        action = np.stack(group["action"].to_numpy()).astype(np.float32)
        state = np.stack(group["observation.state"].to_numpy()).astype(np.float32)
        action_chunk = _pad_last(action, 32)
        future_state = _pad_last(state[1:], 32)
        for values in (action_chunk, future_state):
            errors = _rot6d_error(values)
            rot6d_errors = [max(old, new) for old, new in zip(rot6d_errors, errors)]
        records[int(episode_index)] = {
            "action": _normalize(action_chunk, action_stats),
            "future_state": _normalize(future_state, state_stats),
            "current_state": _normalize(state[:1], state_stats)[0],
        }
    missing = sorted(requested - set(records))
    if missing:
        raise KeyError(f"{rel_path}: missing referenced episode IDs {missing[:10]}")
    return {
        "rel_path": rel_path,
        "records": records,
        "rot6d_errors": rot6d_errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-statistics", type=Path, required=True)
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-action-rms", type=float, default=1.0e-6)
    parser.add_argument("--min-future-state-rms", type=float, default=1.0e-4)
    parser.add_argument("--max-current-state-abs", type=float, default=1.0e-5)
    parser.add_argument("--max-rot6d-orthogonality-error", type=float, default=1.0e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_tasks = {line.strip() for line in args.tasks_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    stats_payload = json.loads(args.dataset_statistics.read_text(encoding="utf-8"))
    stats = stats_payload["new_embodiment"]
    expected_modes = [
        "min_max",
        "min_max",
        "min_max",
        "none",
        "none",
        "none",
        "none",
        "none",
        "none",
        "binary",
        "min_max",
        "min_max",
        "min_max",
        "none",
        "none",
        "none",
        "none",
        "none",
        "none",
        "binary",
    ]
    data_config = ROBOT_TYPE_CONFIG_MAP["actionfollowing_delta_ee_rot6d32"]
    configured_modes = {}
    for key in data_config.state_keys:
        configured_modes[key] = data_config.state_normalization_modes.get(key, "none")
    for key in data_config.action_keys:
        configured_modes[key] = data_config.action_normalization_modes.get(key, "none")
    for modality, keys in (
        ("state", data_config.state_keys),
        ("action", data_config.action_keys),
    ):
        # The six modality blocks are [3, 6, 1, 3, 6, 1], not equal-sized.
        expanded_modes = []
        for key, width in zip(keys, (3, 6, 1, 3, 6, 1)):
            expanded_modes.extend([configured_modes[key]] * width)
        if expanded_modes != expected_modes:
            raise ValueError(f"{modality} normalization does not keep Rot6D native")
    stored_action_modes = stats["action"].get("normalization_modes")
    if stored_action_modes is not None and stored_action_modes != expected_modes:
        raise ValueError("stored action normalization modes disagree with current config")

    groups = []
    requested_by_path: dict[str, set[int]] = defaultdict(set)
    tasks = Counter()
    pair_count = 0
    raw_action_min = float("inf")
    raw_future_min = float("inf")
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            group = json.loads(line)
            if group.get("format") != "wanworld_intervention_pair_group_v1":
                raise ValueError(f"unsupported format at line {line_number}")
            if group.get("context_assurance") != "observable_strict_v1":
                raise ValueError(f"unexpected context assurance at line {line_number}")
            checks = group.get("context_checks", {})
            required_checks = (
                "decoded_lhr3_initial_frames_exact",
                "instruction_json_exact",
                "scene_info_json_exact",
            )
            if not all(checks.get(key) is True for key in required_checks):
                raise ValueError(f"failed observable context check at line {line_number}")
            if checks.get("full_simulator_snapshot_verified") is not False:
                raise ValueError(f"unexpected simulator assurance at line {line_number}")
            members = group.get("members", [])
            pair_metrics = {tuple(metric["member_indices"]): metric for metric in group.get("pair_metrics", [])}
            if len(members) < 2 or not group.get("pairs"):
                raise ValueError(f"empty group at line {line_number}")
            for member in members:
                requested_by_path[str(member["rel_path"])].add(int(member["trajectory_id"]))
                if int(member.get("start", 0)) != 0:
                    raise ValueError(f"unsupported nonzero member start at line {line_number}")
            for pair in group["pairs"]:
                if len(pair) != 2 or pair[0] == pair[1] or min(pair) < 0 or max(pair) >= len(members):
                    raise ValueError(f"invalid member pair at line {line_number}: {pair}")
                metric = pair_metrics.get(tuple(pair))
                if metric is None:
                    raise ValueError(f"missing pair metric at line {line_number}: {pair}")
                raw_action_min = min(raw_action_min, float(metric["raw_action_rms"]))
                raw_future_min = min(raw_future_min, float(metric["future_state_rms"]))
                pair_count += 1
            tasks[str(group["task"])] += len(group["pairs"])
            groups.append(group)
    if set(tasks) != expected_tasks:
        raise ValueError(
            f"task coverage mismatch: missing={sorted(expected_tasks - set(tasks))}, "
            f"extra={sorted(set(tasks) - expected_tasks)}"
        )
    if raw_action_min < args.min_action_rms or raw_future_min < args.min_future_state_rms:
        raise ValueError("canonical pair thresholds are violated")

    payloads = [
        (
            str(args.data_root),
            rel_path,
            sorted(episode_ids),
            stats["action"],
            stats["state"],
        )
        for rel_path, episode_ids in sorted(requested_by_path.items())
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        loaded = list(executor.map(_read_rel_path, payloads, chunksize=1))
    records = {
        (item["rel_path"], episode_id, 0): record for item in loaded for episode_id, record in item["records"].items()
    }
    rot6d_errors = [max(item["rot6d_errors"][index] for item in loaded) for index in range(3)]
    if max(rot6d_errors) > args.max_rot6d_orthogonality_error:
        raise ValueError(f"invalid native Rot6D vectors: max errors={rot6d_errors}")

    transformed_action_min = float("inf")
    transformed_future_min = float("inf")
    current_state_max = 0.0
    for group in groups:
        members = group["members"]
        for first_index, second_index in group["pairs"]:
            selected = []
            for member_index in (first_index, second_index):
                member = members[member_index]
                key = (
                    str(member["rel_path"]),
                    int(member["trajectory_id"]),
                    int(member.get("start", 0)),
                )
                selected.append(records[key])
            action_rms = float(np.sqrt(np.mean(np.square(selected[0]["action"] - selected[1]["action"]))))
            future_rms = float(np.sqrt(np.mean(np.square(selected[0]["future_state"] - selected[1]["future_state"]))))
            current_abs = float(np.max(np.abs(selected[0]["current_state"] - selected[1]["current_state"])))
            transformed_action_min = min(transformed_action_min, action_rms)
            transformed_future_min = min(transformed_future_min, future_rms)
            current_state_max = max(current_state_max, current_abs)
    if transformed_action_min < args.min_action_rms:
        raise ValueError("a pair collapsed after native-Rot6D action transforms")
    if transformed_future_min < args.min_future_state_rms:
        raise ValueError("a future-state pair collapsed after native-Rot6D transforms")
    if current_state_max > args.max_current_state_abs:
        raise ValueError("paired current states differ after native-Rot6D transforms")

    report = {
        "format": "wanworld_intervention_pair_manifest_audit_v1",
        "status": "pass",
        "manifest": str(args.manifest),
        "dataset_statistics": str(args.dataset_statistics),
        "data_root": str(args.data_root),
        "pair_groups": len(groups),
        "pairs": pair_count,
        "tasks": len(tasks),
        "referenced_rel_paths": len(requested_by_path),
        "referenced_members": len(records),
        "pairs_per_task": dict(sorted(tasks.items())),
        "context_assurance": "observable_strict_v1",
        "full_simulator_snapshot_verified": False,
        "action_state_protocol": "20D; position=minmax; Rot6D=native; gripper=binary",
        "rot6d_convention": EXPECTED_ROT6D_CONVENTION,
        "minimum_raw_action_rms": raw_action_min,
        "minimum_raw_future_state_rms": raw_future_min,
        "minimum_transformed_action_rms": transformed_action_min,
        "minimum_transformed_future_state_rms": transformed_future_min,
        "maximum_transformed_current_state_abs": current_state_max,
        "maximum_rot6d_norm_first_error": rot6d_errors[0],
        "maximum_rot6d_norm_second_error": rot6d_errors[1],
        "maximum_rot6d_dot_error": rot6d_errors[2],
    }
    output = args.output or args.manifest.with_suffix(".audit.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
