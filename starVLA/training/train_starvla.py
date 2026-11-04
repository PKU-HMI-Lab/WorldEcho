# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import json
import os
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.utils import GradientAccumulationPlugin, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.gradient_accumulation import (
    AccumulationMetricWindow,
    backward_and_optimizer_step,
)
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, normalize_dotlist_args

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def build_accelerator(cfg) -> Accelerator:
    """Create Accelerator after CLI config is merged so accumulation is honored."""
    deepspeed_plugin = DeepSpeedPlugin()
    dist_timeout_minutes = int(os.environ.get("TORCH_DIST_TIMEOUT_MINUTES", "1440"))
    process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=dist_timeout_minutes))
    gradient_accumulation_steps = int(getattr(cfg.trainer, "gradient_accumulation_steps", 1))
    gradient_accumulation_plugin = GradientAccumulationPlugin(
        num_steps=gradient_accumulation_steps,
        sync_each_batch=True,
    )
    accel = Accelerator(
        deepspeed_plugin=deepspeed_plugin,
        gradient_accumulation_plugin=gradient_accumulation_plugin,
        kwargs_handlers=[process_group_kwargs],
    )
    accel.print(accel.state)
    return accel


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _cfg_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_deepspeed_zero3(accelerator: Accelerator) -> bool:
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if plugin is None:
        return False
    return int(plugin.deepspeed_config["zero_optimization"]["stage"]) == 3


def _state_dict_for_save(accelerator: Accelerator, model):
    # ZeRO-3's consolidated state dict is a collective: all ranks must enter it.
    if accelerator.is_main_process or _is_deepspeed_zero3(accelerator):
        return accelerator.get_state_dict(model)
    return None


def _summarize_robotwin_mix(cfg) -> dict:
    from starVLA.dataloader.robotwin import ROBOTWIN_50_TASKS, training_sources

    data = cfg.datasets.vla_data
    if data.data_mix != "robotwin":
        raise ValueError("The supported training data entry is 'robotwin'")
    sources = training_sources()
    source_counts = {}
    for source in sources:
        family = "clean" if source.kind == "clean_lerobot" else source.rel_path.split("/", 1)[0]
        source_counts[family] = source_counts.get(family, 0) + 1
    return {
        "data_mix": "robotwin",
        "clean_data_root_dir": str(data.clean_data_root_dir),
        "enhanced_data_root_dir": str(data.enhanced_data_root_dir),
        "registry_found": True,
        "entry_count": len(sources),
        "task_count": len(ROBOTWIN_50_TASKS),
        "tasks": list(ROBOTWIN_50_TASKS),
        "source_counts": source_counts,
        "robot_types": ["actionfollowing_delta_ee_rot6d32"],
    }


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # Save full config (all parameters) immediately
        if isinstance(cfg, AccessTrackedConfig):
            cfg.save_full_config(output_dir / "config.full.yaml")
            logger.info(f"📋 Full configuration saved to {output_dir / 'config.full.yaml'}")

    return output_dir


def seed_model_initialization(cfg) -> int:
    """Seed every rank identically before constructing random model modules."""
    model_seed = int(cfg.seed) if hasattr(cfg, "seed") else 3047
    set_seed(model_seed)
    return model_seed


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()
        self.last_step_metrics = {}
        self.data_mix_summary = _summarize_robotwin_mix(cfg)

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        self._init_wandb()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-train",
            )

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            resume_step = getattr(self.config.trainer, "resume_step", None)
            self.completed_steps = int(resume_step) if resume_step is not None else 0
            self.resume_from_checkpoint = pretrained_checkpoint
            if self.completed_steps > 0:
                logger.info(
                    "Loaded model-only checkpoint: %s, continuing the global step/LR schedule "
                    "from step %d (optimizer state is reinitialized)",
                    pretrained_checkpoint,
                    self.completed_steps,
                )
            else:
                logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: 0")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _checkpoint_epoch(self) -> float:
        try:
            dataloader_len = len(self.vla_train_dataloader)
            if dataloader_len > 0:
                return round(float(self.completed_steps) / float(dataloader_len), 6)
        except Exception:
            pass
        return 0.0

    def _append_checkpoint_manifest(self, ckpt_path: str, step_metrics: dict | None, checkpoint_kind: str) -> None:
        if not self.accelerator.is_main_process:
            return

        metrics = _json_safe(step_metrics or self.last_step_metrics or {})
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": str(self.config.run_id),
            "run_root_dir": str(self.config.run_root_dir),
            "output_dir": str(self.config.output_dir),
            "checkpoint_kind": checkpoint_kind,
            "step": int(self.completed_steps),
            "epoch": self._checkpoint_epoch(),
            "ckpt_path": str(ckpt_path),
            "save_format": str(getattr(self.config.trainer, "save_format", "pt")),
            "global_batch_size": int(self.total_batch_size),
            "num_processes": int(self.accelerator.num_processes),
            "gradient_accumulation_steps": int(self.config.trainer.gradient_accumulation_steps),
            "data": _json_safe(self.data_mix_summary),
            "metrics": metrics,
        }
        for key in (
            "loss",
            "action_loss",
            "loss_gen",
            "loss_state",
            "loss_action_forcing",
            "data_time",
            "model_time",
        ):
            if isinstance(metrics, dict) and key in metrics:
                record[key] = metrics[key]

        manifest_path = os.path.join(self.config.output_dir, "checkpoint_manifest.jsonl")
        with open(manifest_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _save_checkpoint(self, step_metrics: dict | None = None):
        """Save current training state."""
        _empty_cuda_cache()
        state_dict = _state_dict_for_save(self.accelerator, self.model)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

            if state_dict is None:
                raise RuntimeError("main process did not receive a consolidated state dict")
            if save_format == "safetensors":
                from safetensors.torch import save_file

                checkpoint_file = checkpoint_path + "_model.safetensors"
                save_file(state_dict, checkpoint_file)
            elif save_format == "pt":
                checkpoint_file = checkpoint_path + "_pytorch_model.pt"
                torch.save(state_dict, checkpoint_file)
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self._append_checkpoint_manifest(checkpoint_file, step_metrics, checkpoint_kind="periodic")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                full_cfg_path = output_dir / "config.full.yaml"
                logger.info(f"📦 Saving full merged configuration to `{full_cfg_path}`...")
                self.config.save_full_config(full_cfg_path)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and dist.get_rank() == 0:
            metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            wandb.log(metrics, step=self.completed_steps)
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def _log_slow_batch_metadata(self, batch_vla, data_time: float):
        """Print local-rank sample metadata when data loading is slow."""
        if not _cfg_bool(os.environ.get("STARVLA_DEBUG_SAMPLE_METADATA", "0")):
            return

        threshold = float(os.environ.get("STARVLA_DEBUG_SAMPLE_DATA_THRESHOLD", "1.0") or 1.0)
        if data_time < threshold:
            return

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        limit = int(os.environ.get("STARVLA_DEBUG_SAMPLE_METADATA_MAX", "4") or 4)
        metadata = []
        for sample in list(batch_vla)[:limit]:
            if isinstance(sample, dict):
                metadata.append(sample.get("_debug_metadata", {}))

        payload = {
            "rank": int(rank),
            "step": int(self.completed_steps + 1),
            "data_time": round(float(data_time), 4),
            "num_samples": len(batch_vla) if hasattr(batch_vla, "__len__") else None,
            "metadata": metadata,
        }
        print(f"[STARVLA_DEBUG_SLOW_BATCH] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)

    def _save_config_snapshot(self):
        """Save accessed config snapshot. Called at train start and each checkpoint."""
        if self.accelerator.is_main_process and isinstance(self.config, AccessTrackedConfig):
            output_dir = Path(self.config.output_dir)
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved to {output_dir / 'config.yaml'}")

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._save_config_snapshot()
        self._create_data_iterators()
        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process
        )
        metric_window = AccumulationMetricWindow()

        while self.completed_steps < self.config.trainer.max_train_steps:
            if _cfg_bool(os.environ.get("STARVLA_PROFILE_FULL_STEP", "0")):
                torch.cuda.synchronize()
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()
            self._log_slow_batch_metadata(batch_vla, t_end_data - t_start_data)

            t_start_model = time.perf_counter()
            microbatch_metrics, did_optimizer_step = self._train_step(batch_vla)
            if _cfg_bool(os.environ.get("STARVLA_PROFILE_FULL_STEP", "0")):
                torch.cuda.synchronize()
            t_end_model = time.perf_counter()
            data_time = t_end_data - t_start_data
            model_time = t_end_model - t_start_model
            metric_window.add(
                microbatch_metrics,
                data_time=data_time,
                model_time=model_time,
            )

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{data_time:.3f}",
                        "model_times": f"{model_time:.3f}",
                    }
                )

            if not did_optimizer_step:
                continue

            progress_bar.update(1)
            self.completed_steps += 1
            step_metrics = metric_window.pop()
            pair_fraction = float(step_metrics.get("pair/batch_fraction", 0.0) or 0.0)
            if pair_fraction > 0.0:
                # Pair-only diagnostics are absent on ordinary microbatches.
                # AccumulationMetricWindow divides all numeric sums by the
                # total microbatch count, so undo that dilution while keeping
                # pair/batch_fraction itself as the observed schedule rate.
                for key in tuple(step_metrics):
                    if key.startswith("pair/") and key != "pair/batch_fraction":
                        step_metrics[key] = step_metrics[key] / pair_fraction
            intervention_pair_fraction = float(step_metrics.get("intervention_effect/pair_fraction", 0.0) or 0.0)
            if intervention_pair_fraction > 0.0:
                for key in tuple(step_metrics):
                    if key.startswith("intervention_effect/") and key != "intervention_effect/pair_fraction":
                        step_metrics[key] = step_metrics[key] / intervention_pair_fraction

            eval_interval = int(getattr(self.config.trainer, "eval_interval", 0) or 0)
            if eval_interval > 0 and self.completed_steps > 0 and self.completed_steps % eval_interval == 0:
                _empty_cuda_cache()
                step_metrics = self.eval_world_model(step_metrics)
                _empty_cuda_cache()

            rank_timing = self._log_rank_timing(step_metrics["data_time"], step_metrics["model_time"])
            if rank_timing is not None:
                step_metrics.update(rank_timing)
            self.last_step_metrics = dict(step_metrics)
            self._log_metrics(step_metrics)

            save_interval = int(getattr(self.config.trainer, "save_interval", 0) or 0)
            if save_interval > 0 and self.completed_steps % save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint(step_metrics)

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def _log_rank_timing(self, data_time: float, model_time: float):
        """Log all-rank timing to identify slow ranks hidden behind collectives."""
        if not _cfg_bool(os.environ.get("STARVLA_DEBUG_RANK_TIMING", "0")):
            return

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if dist.is_available() and dist.is_initialized():
            local = torch.tensor(
                [float(rank), float(data_time), float(model_time)],
                device=self.accelerator.device,
                dtype=torch.float64,
            )
            gathered = [torch.zeros_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local)
            timing = torch.stack(gathered).detach().cpu().numpy()
        else:
            timing = np.array([[float(rank), float(data_time), float(model_time)]], dtype=np.float64)

        if not self.accelerator.is_main_process:
            return

        freq = int(os.environ.get("STARVLA_DEBUG_RANK_TIMING_FREQ", "20") or 20)
        data_threshold = float(os.environ.get("STARVLA_DEBUG_RANK_DATA_THRESHOLD", "1.0") or 1.0)
        model_threshold = float(os.environ.get("STARVLA_DEBUG_RANK_MODEL_THRESHOLD", "5.0") or 5.0)
        data_times = timing[:, 1]
        model_times = timing[:, 2]
        full_times = data_times + model_times
        rank_metrics = {
            "rank_timing/full_max_s": float(full_times.max()),
            "rank_timing/full_mean_s": float(full_times.mean()),
            "rank_timing/data_max_s": float(data_times.max()),
            "rank_timing/model_max_s": float(model_times.max()),
        }
        max_data_idx = int(np.argmax(data_times))
        max_model_idx = int(np.argmax(model_times))
        should_log = (
            self.completed_steps <= 20
            or (freq > 0 and self.completed_steps % freq == 0)
            or data_times[max_data_idx] >= data_threshold
            or model_times[max_model_idx] >= model_threshold
        )
        if not should_log:
            return rank_metrics

        logger.info(
            "[STARVLA_DEBUG_RANK_TIMING] "
            f"step={self.completed_steps} "
            f"data_min={data_times.min():.4f}s data_mean={data_times.mean():.4f}s "
            f"data_max={data_times[max_data_idx]:.4f}s data_max_rank={int(timing[max_data_idx, 0])} "
            f"model_min={model_times.min():.4f}s model_mean={model_times.mean():.4f}s "
            f"model_max={model_times[max_model_idx]:.4f}s model_max_rank={int(timing[max_model_idx, 0])} "
            f"full_max={full_times.max():.4f}s full_mean={full_times.mean():.4f}s"
        )
        return rank_metrics

    def eval_world_model(self, step_metrics: dict = None) -> float:
        """Run the framework's native eval without assuming action prediction."""
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        if getattr(unwrapped_model, "supports_world_model_eval", False):
            examples = self._get_next_batch()
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    output_dict = self.model.forward(
                        examples,
                        collect_attention_mass=True,
                    )
                reduced_metrics = {}
                diagnostic_prefixes = (
                    "attention_mass/",
                    "cross_attention/",
                    "frame_cross/",
                    "frame_adaln/",
                    "pair/",
                    "intervention_effect/",
                    "action_forcing/",
                )
                for key, value in output_dict.items():
                    if not isinstance(value, torch.Tensor) or value.numel() != 1:
                        continue
                    if key == "loss_video" or key.startswith(diagnostic_prefixes):
                        reduced_metrics[key] = self.accelerator.reduce(value.detach().float(), reduction="mean").item()
                if self.accelerator.is_main_process:
                    for key, value in reduced_metrics.items():
                        if key == "loss_video":
                            step_metrics["eval/loss_video"] = value
                        elif key.startswith(diagnostic_prefixes):
                            step_metrics[f"eval/{key}"] = value
            finally:
                if was_training:
                    self.model.train()
            del examples
            if dist.is_initialized():
                dist.barrier()
            return step_metrics

        raise ValueError("Training evaluation requires a WanWorld model")

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla):
        """Execute single training step."""
        debug_timing = os.environ.get("STARVLA_DEBUG_TIMING", "0").lower() in {"1", "true", "yes", "on"}
        debug_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        step_t0 = time.perf_counter()
        with self.accelerator.accumulate(self.model):
            step_t1 = time.perf_counter()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict.get("action_loss")
                total_loss = output_dict.get("loss", action_loss)
                if total_loss is None:
                    raise KeyError(
                        f"{type(self.accelerator.unwrap_model(self.model)).__name__}.forward must return "
                        "either 'loss' or 'action_loss'"
                    )
            step_t2 = time.perf_counter()

            optimizer_diagnostics = {}
            did_optimizer_step = backward_and_optimizer_step(
                accelerator=self.accelerator,
                model=self.model,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                loss=total_loss,
                gradient_clipping=self.config.trainer.gradient_clipping,
                diagnostics=optimizer_diagnostics,
            )
            step_t3 = time.perf_counter()
            step_t6 = time.perf_counter()

        step_metrics = {}
        if action_loss is not None:
            step_metrics["action_loss"] = action_loss.item()
        step_t7 = time.perf_counter()
        if "loss_gen" in output_dict:
            step_metrics["loss_gen"] = output_dict["loss_gen"].item()
        if "loss_video" in output_dict:
            step_metrics["loss_video"] = output_dict["loss_video"].item()
        if "loss_state" in output_dict:
            step_metrics["loss_state"] = output_dict["loss_state"].item()
        if "loss_action_forcing" in output_dict:
            step_metrics["loss_action_forcing"] = output_dict["loss_action_forcing"].item()
        if "loss" in output_dict:
            step_metrics["loss"] = output_dict["loss"].item()
        for key, value in output_dict.items():
            if key.startswith("pair/") and isinstance(value, torch.Tensor) and value.numel() == 1:
                step_metrics[key] = value.detach().float().item()
            if (
                key.startswith(
                    (
                        "intervention_effect/",
                        "action_forcing/",
                    )
                )
                and isinstance(value, torch.Tensor)
                and value.numel() == 1
            ):
                step_metrics[key] = value.detach().float().item()
        step_metrics.update(optimizer_diagnostics)
        if debug_timing and debug_rank == 0:
            logger.info(
                "[STARVLA_DEBUG_TIMING][train_step] "
                f"accumulate_setup={step_t1 - step_t0:.4f}s "
                f"forward={step_t2 - step_t1:.4f}s "
                f"backward_and_step={step_t3 - step_t2:.4f}s "
                f"post_step={step_t6 - step_t3:.4f}s "
                f"loss_item={step_t7 - step_t6:.4f}s "
                f"optimizer_step={int(did_optimizer_step)}"
            )
        return step_metrics, did_optimizer_step

    def _finalize_training(self):
        """Training end processing."""
        skip_final_save = _cfg_bool(getattr(self.config.trainer, "skip_final_save", False))
        state_dict = None
        if not skip_final_save:
            _empty_cuda_cache()
            state_dict = _state_dict_for_save(self.accelerator, self.model)

        if self.accelerator.is_main_process:
            if skip_final_save:
                logger.info("Training complete. Final model save skipped by trainer.skip_final_save.")
            else:
                save_format = getattr(self.config.trainer, "save_format", "pt")
                final_checkpoint = os.path.join(self.config.output_dir, "final_model")
                os.makedirs(final_checkpoint, exist_ok=True)
                if state_dict is None:
                    raise RuntimeError("main process did not receive a consolidated state dict")
                if save_format == "safetensors":
                    from safetensors.torch import save_file

                    final_file = os.path.join(final_checkpoint, "model.safetensors")
                    save_file(state_dict, final_file)
                elif save_format == "pt":
                    final_file = os.path.join(final_checkpoint, "pytorch_model.pt")
                    torch.save(state_dict, final_file)
                else:
                    raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
                self._append_checkpoint_manifest(final_file, self.last_step_metrics, checkpoint_kind="final")
                logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process:
            wandb.finish()

        self.accelerator.wait_for_everyone()


def main(cfg, accelerator) -> None:
    logger.info("VLA Training :: Warming Up")
    expected_world = os.environ.get("STARVLA_EXPECT_WORLD_SIZE")
    if expected_world is not None and accelerator.num_processes != int(expected_world):
        raise ValueError(f"expected {expected_world} training ranks, got {accelerator.num_processes}")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    # Every rank must construct random-from-scratch modules (LiteAction,
    # action_in and adapters) from the same cfg-controlled state.  The trainer
    # later switches to cfg.seed + rank for rank-local training randomness.
    model_seed = seed_model_initialization(cfg)
    logger.info("Model initialization seed: %d", model_seed)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/robotwin/train_files/worldsync_sim.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    cfg = wrap_config(cfg, cli_overrides=dotlist)

    accelerator = build_accelerator(cfg)

    main(cfg, accelerator)
