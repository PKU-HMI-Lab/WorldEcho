#!/usr/bin/env python3
"""Compute deterministic per-dimension DELTA/DISP scales without decoding video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from starVLA.dataloader.actionfollowing_datasets import get_vla_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--num-samples", type=int, default=8192)
    return parser.parse_args()


class Moments:
    def __init__(self, dim: int) -> None:
        self.count = 0
        self.total = np.zeros(dim, dtype=np.float64)
        self.total2 = np.zeros(dim, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.total.size)
        if not np.isfinite(values).all():
            raise ValueError("non-finite AFE target encountered")
        self.count += int(values.shape[0])
        self.total += values.sum(axis=0)
        self.total2 += np.square(values).sum(axis=0)

    def payload(self) -> tuple[list[float], list[float]]:
        mean = self.total / self.count
        variance = np.maximum(self.total2 / self.count - np.square(mean), 0.0)
        std = np.maximum(np.sqrt(variance), 1.0e-4)
        return mean.tolist(), std.tolist()


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("num-samples must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = OmegaConf.load(args.config)
    data_cfg = OmegaConf.merge(
        cfg.datasets.vla_data,
        OmegaConf.create(
            {
                "include_future_state": True,
                "action_dim": 20,
                "state_dim": 20,
                "past_action_window_size": 0,
                "future_action_window_size": 31,
            }
        ),
    )
    mixture = get_vla_dataset(data_cfg=data_cfg, seed=args.seed)
    delta = Moments(20)
    disp = Moments(20)
    selected_records = []

    for index in range(args.num_samples):
        flat_index = mixture._sample_cdf_index(index, epoch=0, length=args.num_samples)
        dataset_index, sample_index = mixture._sample_index[flat_index]
        sample = mixture.datasets[dataset_index].samples[sample_index]
        start = int(sample["start"])
        trajectory_id = int(sample["trajectory_id"])
        selected_records.append((dataset_index, trajectory_id, sample_index, start))

    for dataset_index, _trajectory_id, sample_index, start in sorted(selected_records):
        dataset = mixture.datasets[dataset_index]
        sample = dataset.samples[sample_index]
        base_indices = np.arange(start, start + 33, dtype=np.int64)
        _raw, states = dataset._get_lerobot_state_indices(sample, base_indices)
        states = np.asarray(states, dtype=np.float64)
        if states.shape != (33, 20):
            raise ValueError(f"expected state window (33,20), got {states.shape}")
        delta.update(states[1:] - states[:-1])
        disp.update(states[1:] - states[:1])

    delta_mean, delta_std = delta.payload()
    disp_mean, disp_std = disp.payload()
    payload = {
        "format": "wanworld_afe_target_stats_v1",
        "state_dim": 20,
        "data_mix": str(data_cfg.data_mix),
        "seed": args.seed,
        "sampling": "deterministic_mixture_cdf_epoch0",
        "sample_count": args.num_samples,
        "target_value_count": delta.count,
        "delta_mean": delta_mean,
        "delta_std": delta_std,
        "disp_mean": disp_mean,
        "disp_std": disp_std,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
