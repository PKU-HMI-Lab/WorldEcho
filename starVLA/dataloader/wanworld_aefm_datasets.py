"""Compatibility imports for historical AEFM scripts and sample metadata."""

from starVLA.dataloader.intervention_pairs import (
    InterventionPairDataset,
    _load_pair_manifest,
    get_actionfollowing_dataset,
    make_intervention_collate_fn,
)


class WanWorldAEFMMixtureDataset(InterventionPairDataset):
    pair_metadata_key = "aefm_pair"


def get_vla_dataset(data_cfg, mode="train", seed=42, **kwargs):
    base = get_actionfollowing_dataset(data_cfg=data_cfg, mode=mode, seed=seed, **kwargs)
    return WanWorldAEFMMixtureDataset(base, data_cfg=data_cfg, seed=seed)


make_wanworld_aefm_collate_fn = make_intervention_collate_fn

__all__ = ["WanWorldAEFMMixtureDataset", "_load_pair_manifest", "get_vla_dataset", "make_wanworld_aefm_collate_fn"]
