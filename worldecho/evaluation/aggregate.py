"""Paper aggregation over complete, already-scored queries.

This validates aggregation inputs, not the identity of the submitted paper,
checkpoint, scoring models or final benchmark cohort.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from worldecho.records import ChunkRecord, MetricRecord
from worldecho.io import read_chunks, read_metrics
from worldecho.evaluation.visual_gate import VISUAL_GATE_CHECK_NAMES

VISUAL_FAILURE_PENALTY = 0.3


def _unique_ids(rows, label: str) -> set[str]:
    counts = Counter(row.chunk_id for row in rows)
    if not counts:
        raise ValueError(f"{label} is empty")
    if any(not isinstance(key, str) or not key.strip() for key in counts):
        raise ValueError(f"{label} contains an empty or invalid chunk_id")
    duplicates = [key for key, count in counts.items() if count != 1]
    if duplicates:
        raise ValueError(f"duplicate {label} chunk_ids: {duplicates[:3]}")
    return set(counts)


def _raw_and_pass(record: MetricRecord) -> tuple[float, bool]:
    payload = record.metrics
    if payload.get("error"):
        raise ValueError(f"evaluation error for {record.chunk_id}")
    gate = payload["visual_gate"]
    if gate["enabled"] is not True or gate["short_circuit"] is not False:
        raise ValueError(
            f"all visual gates must be enabled without short-circuit: {record.chunk_id}"
        )
    checks = gate["checks"]
    for name in VISUAL_GATE_CHECK_NAMES:
        check = checks[name]
        if check["enabled"] is not True or type(check["passed"]) is not bool:
            raise ValueError(f"disabled or invalid {name}: {record.chunk_id}")
        if type(check["skipped"]) is not bool:
            raise ValueError(f"invalid skipped flag for {name}: {record.chunk_id}")
        if check["skipped"]:
            # The existing motion protocol explicitly accepts fully static clips.
            # Insufficient frames, disabled models and failed execution are not passes.
            static = (
                name == "motion_smoothness"
                and check["reason"] == "no_dynamic_frame_pairs"
                and check["passed"] is True
                and check["details"]["candidate_pairs"] > 0
                and check["details"]["evaluated_pairs"] == 0
                and check["details"]["skipped_static_pairs"] == check["details"]["candidate_pairs"]
            )
            if not static:
                raise ValueError(f"unexecuted {name}: {record.chunk_id}")
        elif check["reason"] is not None:
            # Arm integrity returns a model explanation on both valid PASS and
            # FAIL verdicts. It is not an execution-error or skip reason.
            details = check["details"]
            explanation = (
                name == "arm_integrity"
                and isinstance(check["reason"], str)
                and details.get("reason") == check["reason"]
                and type(details.get("intact")) is bool
                and details["intact"] == check["passed"]
                and details.get("passed") == check["passed"]
                and check["score"] == float(details["intact"])
            )
            if not explanation:
                raise ValueError(f"unexpected {name} execution reason: {record.chunk_id}")
        if not check["skipped"]:
            value = check["score"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"nonfinite or missing {name} score: {record.chunk_id}")
        if check.get("error") or check["details"].get("error"):
            raise ValueError(f"{name} execution error: {record.chunk_id}")
    passed = all(checks[name]["passed"] for name in VISUAL_GATE_CHECK_NAMES)
    if type(record.visual_gate_pass) is not bool or type(gate["passed"]) is not bool:
        raise ValueError(f"invalid visual pass flag: {record.chunk_id}")
    if record.visual_gate_pass != passed or gate["passed"] != passed:
        raise ValueError(f"inconsistent visual pass flags: {record.chunk_id}")
    ee = payload["trajectory_alignment"]
    if ee["skipped"] is not False or ee["metric"] != "pose_two_arm_mean_dtw":
        raise ValueError(f"a raw pose NDTW score is required for every query: {record.chunk_id}")
    if ee.get("error"):
        raise ValueError(f"trajectory execution error: {record.chunk_id}")
    score = ee["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"invalid raw score: {record.chunk_id}")
    if not math.isfinite(score) or score < 0:
        raise ValueError(f"nonfinite or negative raw score: {record.chunk_id}")
    if isinstance(record.raw_pose_ndtw, bool) or record.raw_pose_ndtw != score:
        raise ValueError(f"inconsistent raw score fields: {record.chunk_id}")
    return float(score), passed


def summarize_paper(chunks: list[ChunkRecord], metrics: list[MetricRecord]) -> dict:
    chunk_ids = _unique_ids(chunks, "manifest")
    metric_ids = _unique_ids(metrics, "metrics")
    if chunk_ids != metric_ids:
        raise ValueError("manifest and metrics must contain exactly the same chunk_ids")
    models = {item.wm_name for item in metrics}
    if len(models) != 1 or any(not isinstance(m, str) or not m.strip() for m in models):
        raise ValueError("metrics must contain exactly one nonempty model name")
    tasks = {chunk.chunk_id: chunk.task for chunk in chunks}
    if any(not isinstance(t, str) or not t.strip() for t in tasks.values()):
        raise ValueError("every manifest query requires a nonempty task")
    by_task = defaultdict(list)
    for item in metrics:
        by_task[tasks[item.chunk_id]].append(_raw_and_pass(item))
    task_scores = {}
    for task, rows in sorted(by_task.items()):
        task_scores[task] = {
            "num_queries": len(rows),
            "raw_pose_ndtw": fmean(raw for raw, _ in rows),
            "integrity_gated_error": fmean(
                raw if passed else VISUAL_FAILURE_PENALTY for raw, passed in rows
            ),
            "visual_pass_count": sum(passed for _, passed in rows),
        }
    pass_count = sum(row["visual_pass_count"] for row in task_scores.values())
    return {
        "schema_version": 1,
        "aggregation_protocol": "worldecho-task-macro-fixed0.30-v1",
        "scope": "Aggregation of the supplied complete cohort; not verification of paper-result reproduction.",
        "model": next(iter(models)),
        "num_queries": len(metrics),
        "num_tasks": len(task_scores),
        "visual_failure_penalty": VISUAL_FAILURE_PENALTY,
        "raw_pose_ndtw_task_macro": fmean(row["raw_pose_ndtw"] for row in task_scores.values()),
        "integrity_gated_error_task_macro": fmean(
            row["integrity_gated_error"] for row in task_scores.values()
        ),
        "visual_pass_count": pass_count,
        "visual_pass_rate": pass_count / len(metrics),
        "by_task": task_scores,
    }


def write_paper_summary(
    manifest_path: str | Path, metrics_path: str | Path, output: str | Path
) -> None:
    manifest_path, metrics_path, output = map(Path, (manifest_path, metrics_path, output))
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    summary = summarize_paper(read_chunks(manifest_path), read_metrics(metrics_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
