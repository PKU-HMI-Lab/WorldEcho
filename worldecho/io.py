from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, TypeVar

from worldecho.records import ChunkRecord, MetricRecord, PredictionRecord, ensure_parent_dir

RecordT = TypeVar("RecordT", ChunkRecord, PredictionRecord, MetricRecord)


def write_jsonl(path: str | Path, records: Iterable[RecordT]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=True) + "\n")


def append_jsonl(path: str | Path, records: Iterable[RecordT]) -> None:
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=True) + "\n")


def read_metrics(path: str | Path) -> list[MetricRecord]:
    with open(path, "r", encoding="utf-8") as f:
        return [MetricRecord.from_dict(json.loads(line)) for line in f if line.strip()]


def read_rows(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("input manifest is empty")
    ids = [row["chunk_id"] for row in rows]
    if any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("chunk_ids must be nonempty and unique")
    return rows


def relative_path(value: str, parent: Path) -> str:
    if value == "builtin:anypos":
        from worldecho._vendor.anypos import source_root

        return str(source_root())
    path = Path(value).expanduser()
    return str((parent / path).resolve()) if not path.is_absolute() else str(path)


def read_chunks(path: str | Path) -> list[ChunkRecord]:
    """Read public scoring rows; legacy records remain usable for existing results."""
    parent = Path(path).resolve().parent
    result = []
    for row in read_rows(path):
        if "gt" in row:
            source = dict(row["gt"])
            source["path"] = relative_path(source["path"], parent)
            result.append(
                ChunkRecord(
                    row["chunk_id"],
                    row["task"],
                    0,
                    0,
                    "provided",
                    "provided",
                    "",
                    0,
                    "",
                    "",
                    source["path"],
                    "",
                    {"gt_video_source": source},
                )
            )
        else:
            row = dict(row)
            for key in ["initial_obs_path", "action_path", "gt_video_path", "gt_ee_traj_path"]:
                if row[key]:
                    row[key] = relative_path(row[key], parent)
            if "gt_video_source" in row["metadata"]:
                row["metadata"]["gt_video_source"]["path"] = relative_path(
                    row["metadata"]["gt_video_source"]["path"], parent
                )
            result.append(ChunkRecord.from_dict(row))
    return result


def read_predictions(path: str | Path) -> list[PredictionRecord]:
    parent = Path(path).resolve().parent
    result = []
    for row in read_rows(path):
        result.append(
            PredictionRecord(
                row["chunk_id"],
                row["wm_name"],
                relative_path(row["video_path"], parent),
                row.get("metadata", {}),
            )
        )
    return result


def load_request(row: dict, parent: Path):
    import numpy as np
    from worldecho.records import GenerationRequest
    from worldecho.models.base import validate_request

    required = {"initial_images", "actions", "action_fps", "instruction", "initial_state", "seed"}
    if not required <= row.keys() or set(row) - required - {"chunk_id"}:
        raise ValueError(
            "generation rows must contain only the documented model inputs and optional chunk_id"
        )
    images = {}
    for key, value in row["initial_images"].items():
        path = Path(relative_path(value, parent))
        if path.suffix == ".npy":
            images[key] = np.load(path, allow_pickle=False)
        else:
            from PIL import Image

            with Image.open(path) as im:
                images[key] = np.array(im.convert("RGB"))
    request = GenerationRequest(
        images,
        np.load(relative_path(row["actions"], parent), allow_pickle=False),
        row["action_fps"],
        row["instruction"],
        (
            None
            if row["initial_state"] is None
            else np.load(relative_path(row["initial_state"], parent), allow_pickle=False)
        ),
        row["seed"],
    )
    validate_request(request)
    return request


def read_settings(path: str | Path) -> dict:
    from omegaconf import OmegaConf

    from worldecho.records import rename_legacy_key

    settings = OmegaConf.load(path)
    if "resources" in settings:
        for key in settings.resources:
            settings.resources[key] = relative_path(
                str(settings.resources[key]), Path(path).resolve().parent
            )
    # Resolve explicit environment references but reject unset required values.
    resolved = OmegaConf.to_container(settings, resolve=True, throw_on_missing=True)
    rename_legacy_key(resolved, "ee_trajectory_accuracy", "trajectory_alignment")
    return resolved
