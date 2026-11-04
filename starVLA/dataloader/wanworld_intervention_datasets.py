"""WorldSync training with matched intervention pairs."""

from __future__ import annotations

from typing import Any

from starVLA.dataloader.actionfollowing_datasets import (
    get_vla_dataset as get_actionfollowing_dataset,
    make_actionfollowing_collate_fn,
)
from starVLA.dataloader.intervention_pairs import InterventionPairDataset


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


# Retain the dataset class name for existing imports; sampling uses paper terms.
WanWorldInterventionMixtureDataset = InterventionPairDataset


def get_vla_dataset(data_cfg: Any, mode: str = "train", seed: int = 42, **kwargs: Any):
    ordinary = get_actionfollowing_dataset(
        data_cfg=data_cfg,
        mode=mode,
        seed=seed,
        **kwargs,
    )
    return WanWorldInterventionMixtureDataset(ordinary, data_cfg=data_cfg, seed=seed)


def make_wanworld_intervention_collate_fn(
    data_cfg: Any,
    dataset: WanWorldInterventionMixtureDataset,
):
    if int(_cfg_get(data_cfg, "per_device_batch_size", 0)) != 2:
        raise ValueError("WorldSync matched intervention training requires BS2")
    base_collate = make_actionfollowing_collate_fn(data_cfg)

    def collate(batch):
        dataset.validate_pair_batch(batch)
        return base_collate(batch)

    return collate
