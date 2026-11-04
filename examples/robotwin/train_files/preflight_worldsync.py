#!/usr/bin/env python3
"""Check a WorldSync training config; optionally inspect resources and data.

Run from the repository root. Relative paths follow the trainer's working
directory, not the location of the YAML. No models or CUDA kernels are loaded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from omegaconf import OmegaConf


def check_config(cfg) -> dict:
    """Validate the public data/model interface without touching the filesystem."""
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    expected = {
        "framework.name": "WanWorld",
        "framework.action_dim": 20,
        "framework.action_chunk_size": 32,
        "framework.action_model.action_dim": 20,
        "framework.action_model.state_dim": 20,
        "framework.action_model.action_horizon": 32,
        "framework.action_model.past_action_window_size": 0,
        "framework.action_model.future_action_window_size": 31,
        "datasets.vla_data.dataset_py": "wanworld_intervention_datasets",
        "datasets.vla_data.data_mix": "robotwin",
        "datasets.vla_data.backend": "lerobot_rot6d",
        "datasets.vla_data.lerobot_robot_type": "actionfollowing_delta_ee_rot6d32",
        "datasets.vla_data.action_dim": 20,
        "datasets.vla_data.state_dim": 20,
        "datasets.vla_data.n_action_steps": 32,
        "datasets.vla_data.n_future_steps": 32,
        "datasets.vla_data.num_future_frames": 32,
        "datasets.vla_data.per_device_batch_size": 2,
        "datasets.vla_data.include_future_state": True,
        "datasets.vla_data.include_image_future": True,
    }
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise ValueError(f"{key}: expected {value!r}, got {actual!r}")
    fw, data = cfg.framework, cfg.datasets.vla_data
    if str(fw.get("use_action_forcing_idm", False)).strip().lower() in {"1", "true", "yes", "y", "on"}:
        raise ValueError("IDM Action-Forcing was removed from this release")
    if fw.get("wan_backbone_init", "official") not in {"official", "robot_pretrained"}:
        raise ValueError("wan_backbone_init must be official or robot_pretrained")
    if not 0 <= float(data.intervention_pair_fraction) <= 1:
        raise ValueError("intervention_pair_fraction must be in [0, 1]")
    if fw.get("use_intervention_effect", False) and float(data.intervention_pair_fraction) <= 0:
        raise ValueError("Intervention Effect requires nonzero intervention_pair_fraction")
    for enabled, weight in (
        ("use_intervention_effect", "intervention_effect_weight"),
        ("use_action_forcing_expert", "action_forcing_loss_weight"),
    ):
        if fw.get(enabled, False) and not float(fw.get(weight, 0)) > 0:
            raise ValueError(f"{weight} must be positive when {enabled}=true")
    if fw.get("use_action_forcing_expert", False):
        mode = fw.get("action_forcing_target_mode", "abs")
        if mode not in {"abs", "delta", "disp"}:
            raise ValueError("unsupported action_forcing_target_mode")
        if fw.get("action_forcing_read_scope", "global") not in {"global", "slot"}:
            raise ValueError("unsupported action_forcing_read_scope")
        lo, hi = map(int, str(fw.get("action_forcing_tap_band", "0,29")).split(","))
        layers = int(fw.get("action_forcing_num_layers", 30))
        if not (0 <= lo < hi < 30 and 1 <= layers <= hi - lo + 1):
            raise ValueError("AFE layer count does not fit its tap band")
    return {
        "framework": fw.name,
        "backbone_init": fw.get("wan_backbone_init", "official"),
        "data_mix": data.data_mix,
        "pair_fraction": float(data.intervention_pair_fraction),
    }


def _resource_path(value, *, directory: bool = False) -> Path:
    text = str(value or "").strip()
    if not text or "/path/to/" in text:
        raise ValueError(f"unconfigured resource path: {text!r}")
    path = Path(text)
    if directory:
        if not path.is_dir():
            raise FileNotFoundError(path)
    elif not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty file: {path}")
    return path


def check_resources(cfg) -> dict:
    """Check configured paths and AFE scales without loading model weights."""
    fw, data = cfg.framework, cfg.datasets.vla_data
    checked = {"wan_checkpoint": str(_resource_path(fw.wan_checkpoint, directory=True))}
    if fw.get("wan_backbone_init", "official") == "robot_pretrained":
        checked["wan_robot_checkpoint"] = str(_resource_path(fw.get("wan_robot_checkpoint")))
    checked["intervention_pair_manifest"] = str(_resource_path(data.intervention_pair_manifest))
    if fw.get("use_action_forcing_expert", False):
        mode = fw.get("action_forcing_target_mode", "abs")
        if mode != "abs":
            path = _resource_path(fw.get("action_forcing_target_stats_path"))
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != "wanworld_afe_target_stats_v1" or payload.get("state_dim") != 20:
                raise ValueError("unsupported AFE statistics format/state_dim")
            if payload.get("data_mix") != data.data_mix:
                raise ValueError("AFE statistics data_mix does not match training mixture")
            scales = payload.get(f"{mode}_std")
            if (
                not isinstance(scales, list)
                or len(scales) != 20
                or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 1e-6
                    for x in scales
                )
            ):
                raise ValueError("AFE scales must be 20 finite numbers greater than 1e-6")
            checked["afe_target_stats"] = str(path)
    return checked


def check_data(cfg, statistics_output: Path | None = None) -> dict:
    # Use the trainer's actual loader and transformations, including pair lookup.
    from starVLA.dataloader.wanworld_intervention_datasets import get_vla_dataset

    data = OmegaConf.merge(
        cfg.datasets.vla_data,
        {
            "past_action_window_size": cfg.framework.action_model.past_action_window_size,
            "future_action_window_size": cfg.framework.action_model.future_action_window_size,
        },
    )
    dataset = get_vla_dataset(data, seed=int(cfg.get("seed", 42)))
    if statistics_output is not None:
        if statistics_output.exists():
            raise FileExistsError(statistics_output)
        statistics_output.parent.mkdir(parents=True, exist_ok=True)
        dataset.save_dataset_statistics(statistics_output)
    return {
        "samples": len(dataset),
        "source_datasets": len(dataset.datasets),
        "pair_groups": len(dataset.groups),
        "statistics_output": str(statistics_output) if statistics_output else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-resources", action="store_true")
    parser.add_argument("--check-data", action="store_true", help="index datasets and pair manifests; no video decoding")
    parser.add_argument("--statistics-output", type=Path, help="export normalization statistics with --check-data")
    args = parser.parse_args()
    if args.statistics_output and not args.check_data:
        parser.error("--statistics-output requires --check-data")
    cfg = OmegaConf.load(args.config)
    result = {"config": check_config(cfg)}
    if args.check_resources:
        result["resources"] = check_resources(cfg)
    if args.check_data:
        result["data"] = check_data(cfg, args.statistics_output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
