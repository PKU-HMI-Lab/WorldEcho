"""Scoring worker: one scoring component per fresh Python/CUDA process."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "image_quality",
            "motion_smoothness",
            "eef_visibility",
            "arm_integrity",
            "trajectory",
        ],
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from worldecho.io import read_chunks, read_predictions, read_settings

    def torch_state() -> dict:
        return {
            "cuda_autocast_enabled": torch.is_autocast_enabled("cuda"),
            "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
            "cpu_threads": torch.get_num_threads(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }

    state_before = torch_state()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
    chunks = read_chunks(args.manifest)
    by_id = {p.chunk_id: p for p in read_predictions(args.predictions)}
    cfg = OmegaConf.create(read_settings(args.config))
    results = []
    if args.stage == "trajectory":
        from worldecho._sources import load_chunk_gt_video_rgb
        from worldecho.evaluation.trajectory import (
            EETrajectoryExtractor,
            compute_video_trajectory_alignment_from_frames,
        )

        cfg.trajectory_alignment.save_artifacts_dir = args.artifacts
        extractor = EETrajectoryExtractor(cfg.trajectory_alignment.extraction)
        for index, chunk in enumerate(chunks):
            frames, info = load_chunk_gt_video_rgb(chunk)
            result = compute_video_trajectory_alignment_from_frames(
                frames,
                info,
                by_id[chunk.chunk_id].video_path,
                cfg.trajectory_alignment,
                extractor,
                chunk_id=f"query_{index:06d}",
            )
            results.append({"chunk_id": chunk.chunk_id, "result": result.to_dict()})
    else:
        from worldecho.evaluation.visual_gate import VisualGateRunner, VisualGateRuntime

        runtime = VisualGateRuntime()
        step = next(
            s for s in VisualGateRunner(cfg.visual_gate, runtime).steps() if s.name == args.stage
        )
        for chunk in chunks:
            result = step.run(chunk, by_id[chunk.chunk_id], step.cfg, runtime)
            results.append({"chunk_id": chunk.chunk_id, "result": result})
    evidence = {
        "stage": args.stage,
        "seed": args.seed,
        "results": results,
        "process_id": os.getpid(),
        "parent_process_id": os.getppid(),
        "torch_state_before": state_before,
        "torch_state_after": torch_state(),
    }
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        evidence["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        evidence["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        # Invalid-arm diagnostics may contain Infinity while the valid-arm mean
        # remains finite. The coordinator validates published scores as before.
        json.dump(evidence, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
