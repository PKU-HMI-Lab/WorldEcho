import json
import logging
import os
from pathlib import Path
from omegaconf import OmegaConf

import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")


def build_dataloader(cfg, dataset_py="wanworld_intervention_datasets"):
    """Build the VLA training dataloader.

    The public release supports the RoboTwin simulation data option, designed
    to run with the core supervision signals (AFE + IE) enabled:
      - ``wanworld_intervention_datasets``: RoboTwin sim with intervention pairs
    """

    if dataset_py == "wanworld_intervention_datasets":
        from starVLA.dataloader.wanworld_intervention_datasets import (
            get_vla_dataset,
            make_wanworld_intervention_collate_fn as make_collate_fn,
        )
    else:
        raise ValueError(
            f"Unsupported dataset_py: {dataset_py!r}; supported option is 'wanworld_intervention_datasets' (sim)"
        )

    vla_dataset_cfg = cfg.datasets.vla_data
    am = cfg.framework.action_model
    extra = OmegaConf.create(
        {
            "past_action_window_size": am.past_action_window_size,
            "future_action_window_size": am.future_action_window_size,
            "action_dim": cfg.framework.action_dim,
            "state_dim": getattr(am, "state_dim", cfg.framework.action_dim),
            "steps_cache_dir": str(Path(cfg.output_dir) / "cache" / "steps"),
        }
    )
    vla_dataset_cfg = OmegaConf.merge(vla_dataset_cfg, extra)
    vla_dataset = get_vla_dataset(
        data_cfg=vla_dataset_cfg,
        seed=int(getattr(cfg, "seed", 42)),
    )
    chosen_collate_fn = make_collate_fn(vla_dataset_cfg, vla_dataset)

    num_workers = int(getattr(vla_dataset_cfg, "num_workers", 4))
    pin_memory = _as_bool(getattr(vla_dataset_cfg, "pin_memory", True), default=True)
    persistent_workers = _as_bool(
        getattr(vla_dataset_cfg, "persistent_workers", True),
        default=True,
    )
    prefetch_factor = int(getattr(vla_dataset_cfg, "prefetch_factor", 2))
    dataloader_kwargs = {
        "batch_size": vla_dataset_cfg.per_device_batch_size,
        "collate_fn": chosen_collate_fn,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = persistent_workers
        dataloader_kwargs["prefetch_factor"] = prefetch_factor

    logger.info(
        f"{dataset_py} VLA DataLoader settings: "
        f"batch_size={vla_dataset_cfg.per_device_batch_size}, "
        f"num_workers={num_workers}, pin_memory={pin_memory}, "
        f"persistent_workers={persistent_workers if num_workers > 0 else 'disabled'}, "
        f"prefetch_factor={prefetch_factor if num_workers > 0 else 'disabled'}"
    )
    vla_train_dataloader = DataLoader(vla_dataset, **dataloader_kwargs)
    if (dist.is_initialized() and dist.get_rank() == 0) or not dist.is_initialized():
        output_dir = Path(cfg.output_dir)
        vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
    return vla_train_dataloader
