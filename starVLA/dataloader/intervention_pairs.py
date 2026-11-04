"""Paired-batch wrapper for WorldSync Intervention-Effect supervision.

The ordinary ActionFollowingData mixture is left untouched.  This module
wraps it and replaces a configured fraction of BS2 batches with pairs selected
from an offline, auditable manifest.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from starVLA.dataloader.actionfollowing_datasets import (
    ActionFollowingMixtureDataset,
    get_vla_dataset as get_actionfollowing_dataset,
    make_actionfollowing_collate_fn,
)

logger = logging.getLogger(__name__)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    getter = cfg.get if hasattr(cfg, "get") else lambda key, default: getattr(cfg, key, default)
    if key.startswith("intervention_"):
        legacy = "aefm_" + key.removeprefix("intervention_")
        default = getter(legacy, default)
    return getter(key, default)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _stable_uint64(*parts: Any) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int(np.random.SeedSequence(list(payload)).generate_state(1, dtype=np.uint64)[0])


def _load_pair_manifest(path: Path, *, allow_observable_context_only: bool) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"intervention pair manifest missing: {path}")
    groups = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            group = json.loads(line)
            # Legacy AEFM v1 rows may use a historical model prefix.
            row_format = str(group.get("format", ""))
            if not (row_format.endswith("_aefm_pair_group_v1") or row_format == "wanworld_intervention_pair_group_v1"):
                raise ValueError(f"unsupported intervention manifest row at {path}:{line_number}")
            assurance = str(group.get("context_assurance", ""))
            if assurance == "observable_strict_v1" and not allow_observable_context_only:
                raise ValueError(
                    "intervention manifest has observable-only context matching; set "
                    "datasets.vla_data.intervention_allow_observable_context_only=true "
                    "explicitly for the pilot"
                )
            members = group.get("members", [])
            pairs = group.get("pairs", [])
            if len(members) < 2 or not pairs:
                raise ValueError(f"intervention manifest group has no usable pairs at line {line_number}")
            for pair in pairs:
                if len(pair) != 2 or pair[0] == pair[1]:
                    raise ValueError(f"invalid intervention member pair {pair!r} at line {line_number}")
                if min(pair) < 0 or max(pair) >= len(members):
                    raise ValueError(f"intervention member pair out of bounds at line {line_number}")
            groups.append(group)
    if not groups:
        raise ValueError(f"empty intervention pair manifest: {path}")
    return groups


class InterventionPairDataset(Dataset):
    """Mix ordinary samples with synchronized, cluster-balanced pair batches."""

    pair_metadata_key = "intervention_pair"

    def __init__(self, base: ActionFollowingMixtureDataset, data_cfg: Any, seed: int):
        self.base = base
        self.seed = int(seed)
        self.dataset_name = f"{base.dataset_name}::intervention"
        self.datasets = base.datasets
        self.pair_fraction = float(_cfg_get(data_cfg, "intervention_pair_fraction", 0.25))
        if not 0.0 <= self.pair_fraction <= 1.0:
            raise ValueError("intervention_pair_fraction must be in [0, 1]")
        self.min_runtime_action_rms = float(_cfg_get(data_cfg, "intervention_min_runtime_action_rms", 1.0e-6))
        if self.min_runtime_action_rms < 0:
            raise ValueError("intervention_min_runtime_action_rms must be non-negative")

        manifest_path = Path(str(_cfg_get(data_cfg, "intervention_pair_manifest", "")))
        self.groups = _load_pair_manifest(
            manifest_path,
            allow_observable_context_only=_as_bool(
                _cfg_get(data_cfg, "intervention_allow_observable_context_only", False)
            ),
        )
        self._epoch = mp.Value("q", 0)
        self._dataset_by_rel_path = {dataset.spec.rel_path: dataset for dataset in self.base.datasets}
        self._sample_lookup: dict[tuple[str, int, int], int] = {}
        for rel_path, dataset in self._dataset_by_rel_path.items():
            for sample_index, sample in enumerate(dataset.samples):
                if "trajectory_id" not in sample:
                    continue
                key = (
                    rel_path,
                    int(sample["trajectory_id"]),
                    int(sample.get("start", 0)),
                )
                if key in self._sample_lookup:
                    raise ValueError(f"duplicate intervention sample lookup key: {key}")
                self._sample_lookup[key] = sample_index

        self._groups_by_task: dict[str, list[dict]] = defaultdict(list)
        for group in self.groups:
            self._validate_group_members(group)
            self._groups_by_task[str(group["task"])].append(group)
        self._tasks = sorted(self._groups_by_task)
        logger.info(
            "%s dataset: groups=%d pairs=%d tasks=%s pair_fraction=%g",
            type(self).__name__,
            len(self.groups),
            sum(len(group["pairs"]) for group in self.groups),
            self._tasks,
            self.pair_fraction,
        )

    def _validate_group_members(self, group: dict) -> None:
        for member in group["members"]:
            rel_path = str(member["rel_path"])
            key = (
                rel_path,
                int(member["trajectory_id"]),
                int(member.get("start", 0)),
            )
            if rel_path not in self._dataset_by_rel_path:
                raise KeyError(f"intervention manifest references {rel_path!r}, absent from the configured data mix")
            if key not in self._sample_lookup:
                raise KeyError(f"intervention manifest member is absent from the LeRobot index: {key}")

    def __len__(self) -> int:
        length = len(self.base)
        return length if length % 2 == 0 else length - 1

    def set_epoch(self, epoch: int) -> None:
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)
        self.base.set_epoch(epoch)

    def _batch_coordinates(self, index: int) -> tuple[int, int, int, int]:
        batch_slot = int(index) // 2
        member_slot = int(index) % 2
        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        rank = int(os.environ.get("RANK", "0"))
        # Accelerate shards whole per-device batches.  Dividing the global
        # batch slot by world size gives the same optimizer-round key on all
        # ranks, so every rank takes the pair/ordinary branch together.
        synchronized_round = batch_slot // world_size
        return batch_slot, member_slot, synchronized_round, rank

    def _is_pair_round(self, synchronized_round: int) -> bool:
        threshold = int(self.pair_fraction * (1 << 64))
        draw = _stable_uint64(self.seed, int(self._epoch.value), synchronized_round, "pair")
        return draw < threshold

    def _select_pair(self, synchronized_round: int, rank: int) -> tuple[dict, tuple[int, int]]:
        epoch = int(self._epoch.value)
        task = self._tasks[_stable_uint64(self.seed, epoch, synchronized_round, rank, "task") % len(self._tasks)]
        task_groups = self._groups_by_task[task]
        group = task_groups[_stable_uint64(self.seed, epoch, synchronized_round, rank, "group") % len(task_groups)]
        pairs = group["pairs"]
        pair = pairs[_stable_uint64(self.seed, epoch, synchronized_round, rank, "members") % len(pairs)]
        return group, (int(pair[0]), int(pair[1]))

    def _load_member(self, member: dict) -> dict:
        rel_path = str(member["rel_path"])
        dataset = self._dataset_by_rel_path[rel_path]
        key = (
            rel_path,
            int(member["trajectory_id"]),
            int(member.get("start", 0)),
        )
        return dataset[self._sample_lookup[key]]

    def __getitem__(self, index: int) -> dict[str, Any]:
        _batch_slot, member_slot, synchronized_round, rank = self._batch_coordinates(index)
        if not self._is_pair_round(synchronized_round):
            return self.base[index]

        group, pair = self._select_pair(synchronized_round, rank)
        selected_member_index = pair[member_slot]
        member = group["members"][selected_member_index]
        sample = self._load_member(member)
        sample[self.pair_metadata_key] = {
            "is_pair": True,
            "pair_group_id": str(group["pair_group_id"]),
            "member_index": int(member_slot),
            "manifest_member_index": int(selected_member_index),
            "task": str(group["task"]),
            "context_assurance": str(group["context_assurance"]),
        }
        return sample

    def validate_pair_batch(self, batch: list[dict]) -> None:
        if len(batch) != 2:
            raise ValueError(f"intervention requires per-device batch size 2, got {len(batch)}")
        metadata = [sample.get(self.pair_metadata_key) for sample in batch]
        if not any(metadata):
            return
        if not all(metadata):
            raise ValueError("intervention produced a mixed pair/ordinary batch")
        if metadata[0]["pair_group_id"] != metadata[1]["pair_group_id"]:
            raise ValueError("intervention produced mismatched pair groups")
        actions = [np.asarray(sample["action"], dtype=np.float32) for sample in batch]
        action_rms = float(np.sqrt(np.mean(np.square(actions[0] - actions[1]))))
        if action_rms < self.min_runtime_action_rms:
            raise ValueError(f"intervention pair actions are too similar after transforms: rms={action_rms:g}")

    def save_dataset_statistics(self, path: Path) -> None:
        self.base.save_dataset_statistics(path)
        payload = {
            "format": "wanworld_intervention_dataset_v1",
            "pair_fraction": self.pair_fraction,
            "groups": len(self.groups),
            "pairs": sum(len(group["pairs"]) for group in self.groups),
            "tasks": self._tasks,
        }
        path.with_name("wanworld_intervention_sampling_metadata.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


def get_vla_dataset(data_cfg: Any, mode: str = "train", seed: int = 42, **kwargs: Any):
    base = get_actionfollowing_dataset(data_cfg=data_cfg, mode=mode, seed=seed, **kwargs)
    return InterventionPairDataset(base, data_cfg=data_cfg, seed=seed)


def make_intervention_collate_fn(data_cfg: Any, dataset: InterventionPairDataset):
    if int(_cfg_get(data_cfg, "per_device_batch_size", 0)) != 2:
        raise ValueError("WorldSync intervention currently requires per_device_batch_size=2")
    base_collate = make_actionfollowing_collate_fn(data_cfg)

    def collate(batch):
        dataset.validate_pair_batch(batch)
        return base_collate(batch)

    return collate
