"""WanWorld: the action-conditioned Wan world model.

The base model is LiteAction + frame-aligned shared-projection AdaLN. Optional
training switches add Intervention-Effect supervision and the hidden-state
Action-Forcing Expert. A separate initialization
switch can strictly overlay robot-pretrained Wan DiT weights without changing
architecture, VAE or T5.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from starVLA.model.framework.WanWorldFrameConditioned import (
    WanWorldFrameConditioned,
)
from starVLA.model.modules.wanworld import (
    ActionForcingExpert,
    build_slot_read_context,
)
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return default


@FRAMEWORK_REGISTRY.register("WanWorld")
class WanWorld(WanWorldFrameConditioned):
    """Action AdaLN world model with optional IE and action forcing."""

    FRAME_ADALN_ENABLED = True
    FRAME_CROSS_LAYERS = ()

    INTERVENTION_EFFECT_EPSILON = 1.0e-6
    INTERVENTION_MIN_TARGET_RMS = 1.0e-4
    INTERVENTION_MAX_INVERSE_WEIGHT = 100.0

    AFE_HIDDEN_SIZE = 512
    AFE_NUM_HEADS = 8

    def _wan_dit_checkpoint_override(self, fw) -> str | None:
        initialization = str(_cfg_get(fw, "wan_backbone_init", "official")).lower()
        if initialization == "official":
            return None
        if initialization != "robot_pretrained":
            raise ValueError(
                f"framework.wan_backbone_init must be 'official' or 'robot_pretrained', got {initialization!r}"
            )
        checkpoint_path = str(_cfg_get(fw, "wan_robot_checkpoint", "")).strip()
        if not checkpoint_path:
            raise ValueError("framework.wan_robot_checkpoint is required when wan_backbone_init=robot_pretrained")
        return checkpoint_path

    def __init__(self, config=None, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        fw = config.framework
        self.use_intervention_effect = _as_bool(_cfg_get(fw, "use_intervention_effect", False))
        self.intervention_effect_weight = float(_cfg_get(fw, "intervention_effect_weight", 0.1))
        if self.intervention_effect_weight < 0:
            raise ValueError("framework.intervention_effect_weight must be non-negative")
        if self.use_intervention_effect and self.intervention_effect_weight <= 0:
            raise ValueError("Intervention Effect is enabled but intervention_effect_weight is not positive")

        self.use_action_forcing_expert = _as_bool(_cfg_get(fw, "use_action_forcing_expert", False))
        self.action_forcing_loss_weight = float(_cfg_get(fw, "action_forcing_loss_weight", 0.1))
        self.action_forcing_num_layers = int(_cfg_get(fw, "action_forcing_num_layers", self.NUM_WAN_LAYERS))
        self.action_forcing_learnable_query = _as_bool(_cfg_get(fw, "action_forcing_learnable_query", False))
        self.action_forcing_learnable_query_shared = _as_bool(
            _cfg_get(fw, "action_forcing_learnable_query_shared", False)
        )
        self.action_forcing_token_timestep = _as_bool(_cfg_get(fw, "action_forcing_token_timestep", False))
        self.action_forcing_tap_band = str(_cfg_get(fw, "action_forcing_tap_band", "0,29")).strip()
        self.action_forcing_read_scope = str(_cfg_get(fw, "action_forcing_read_scope", "global")).strip().lower()
        self.action_forcing_pair_guard = _as_bool(_cfg_get(fw, "action_forcing_pair_guard", False))
        self.action_forcing_target_mode = str(_cfg_get(fw, "action_forcing_target_mode", "abs")).strip().lower()
        self.action_forcing_target_stats_path = str(_cfg_get(fw, "action_forcing_target_stats_path", "")).strip()
        if self.action_forcing_loss_weight < 0:
            raise ValueError("framework.action_forcing_loss_weight must be non-negative")
        if self.action_forcing_read_scope not in {"global", "slot"}:
            raise ValueError("framework.action_forcing_read_scope must be 'global' or 'slot'")
        if self.action_forcing_target_mode not in {"abs", "delta", "disp"}:
            raise ValueError("framework.action_forcing_target_mode must be abs, delta, or disp")
        band_parts = self.action_forcing_tap_band.split(",")
        if len(band_parts) != 2:
            raise ValueError("framework.action_forcing_tap_band must be 'lo,hi'")
        band_lo, band_hi = (int(part) for part in band_parts)
        if not 0 <= band_lo < band_hi <= self.NUM_WAN_LAYERS - 1:
            raise ValueError(f"framework.action_forcing_tap_band must satisfy 0 <= lo < hi <= {self.NUM_WAN_LAYERS - 1}")
        self._action_forcing_tap_band_range = (band_lo, band_hi)
        if not 1 <= self.action_forcing_num_layers <= self.NUM_WAN_LAYERS:
            raise ValueError(
                "framework.action_forcing_num_layers must be in "
                f"[1, {self.NUM_WAN_LAYERS}], got {self.action_forcing_num_layers}"
            )
        if self.use_action_forcing_expert and self.action_forcing_loss_weight <= 0:
            raise ValueError("Action-Forcing Expert is enabled but action_forcing_loss_weight is not positive")

        action_model_cfg = _cfg_get(fw, "action_model", None)
        self.state_dim = int(_cfg_get(action_model_cfg, "state_dim", self.ACTION_DIM))
        target_scale = torch.ones(self.state_dim, dtype=torch.float32)
        if self.use_action_forcing_expert and self.action_forcing_target_mode != "abs":
            target_scale = self._load_action_forcing_target_scale(
                self.action_forcing_target_stats_path,
                self.action_forcing_target_mode,
                self.state_dim,
            )
        self.register_buffer(
            "_action_forcing_target_scale",
            target_scale,
            persistent=False,
        )
        self.action_forcing_expert = None
        self.action_forcing_tap_layers: tuple[int, ...] = ()
        if self.use_action_forcing_expert:
            self.action_forcing_tap_layers = self._band_tap_layers(
                self.action_forcing_num_layers,
                self.NUM_WAN_LAYERS,
                self._action_forcing_tap_band_range,
            )
            self.action_forcing_expert = ActionForcingExpert(
                state_dim=self.state_dim,
                video_hidden_size=self.wan.hidden_size,
                hidden_size=self.AFE_HIDDEN_SIZE,
                num_layers=self.action_forcing_num_layers,
                num_heads=self.AFE_NUM_HEADS,
                future_steps=self.FUTURE_FRAMES,
                learnable_query=self.action_forcing_learnable_query,
                learnable_query_shared=self.action_forcing_learnable_query_shared,
            )

        self._last_training_metrics: dict[str, torch.Tensor] = {}

        self.wan_backbone_init = str(_cfg_get(fw, "wan_backbone_init", "official")).lower()
        expected_variant = os.environ.get("STARVLA_WANWORLD_EXPECTED_VARIANT")
        actual_variant = self.variant_name()
        if expected_variant and expected_variant != actual_variant:
            raise ValueError(
                f"WanWorld launch contract mismatch: expected={expected_variant!r}, actual={actual_variant!r}"
            )
        logger.info(
            "WanWorld initialized: variant=%s backbone_init=%s IE=%s weight=%g "
            "AFE=%s weight=%g layers=%d taps=%s scope=%s target=%s guard=%s "
            "learnq=%s sharedq=%s ts=%s",
            actual_variant,
            self.wan_backbone_init,
            self.use_intervention_effect,
            self.intervention_effect_weight,
            self.use_action_forcing_expert,
            self.action_forcing_loss_weight,
            self.action_forcing_num_layers,
            self.action_forcing_tap_layers,
            self.action_forcing_read_scope,
            self.action_forcing_target_mode,
            self.action_forcing_pair_guard,
            self.action_forcing_learnable_query,
            self.action_forcing_learnable_query_shared,
            self.action_forcing_token_timestep,
        )

    @staticmethod
    def _uniform_tap_layers(
        num_taps: int,
        total_layers: int,
    ) -> tuple[int, ...]:
        """Spread AFE blocks across Wan depth and always read the final layer."""
        if not 1 <= num_taps <= total_layers:
            raise ValueError(f"num_taps must be in [1, {total_layers}], got {num_taps}")
        if num_taps == 1:
            return (total_layers - 1,)
        if num_taps == total_layers:
            return tuple(range(total_layers))
        taps = torch.linspace(0, total_layers - 1, steps=num_taps).round().to(dtype=torch.long).tolist()
        if len(set(taps)) != num_taps or taps[-1] != total_layers - 1:
            raise ValueError(f"failed to create {num_taps} unique taps over {total_layers} layers")
        return tuple(int(index) for index in taps)

    @classmethod
    def _band_tap_layers(
        cls,
        num_taps: int,
        total_layers: int,
        band: tuple[int, int],
    ) -> tuple[int, ...]:
        """Spread AFE taps uniformly inside an inclusive Wan-layer band."""
        band_lo, band_hi = (int(value) for value in band)
        if (band_lo, band_hi) == (0, total_layers - 1):
            return cls._uniform_tap_layers(num_taps, total_layers)
        if not 0 <= band_lo < band_hi <= total_layers - 1:
            raise ValueError(f"tap band must satisfy 0 <= lo < hi <= {total_layers - 1}")
        width = band_hi - band_lo + 1
        if not 1 <= num_taps <= width:
            raise ValueError(f"num_taps must be in [1, {width}] for band {band}")
        taps = torch.linspace(band_lo, band_hi, steps=num_taps).round().to(dtype=torch.long).tolist()
        if len(set(taps)) != num_taps:
            raise ValueError(f"failed to create {num_taps} unique taps in band {band}")
        return tuple(int(index) for index in taps)

    @staticmethod
    def _load_action_forcing_target_scale(
        stats_path: str,
        target_mode: str,
        state_dim: int,
    ) -> torch.Tensor:
        if not stats_path:
            raise ValueError("delta/disp AFE targets require action_forcing_target_stats_path")
        path = Path(stats_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != "wanworld_afe_target_stats_v1":
            raise ValueError(f"unsupported AFE target stats format: {path}")
        if int(payload.get("state_dim", -1)) != state_dim:
            raise ValueError(f"AFE target stats state_dim mismatch: {path}")
        values = payload.get(f"{target_mode}_std")
        scale = torch.as_tensor(values, dtype=torch.float32)
        if scale.shape != (state_dim,):
            raise ValueError(f"AFE {target_mode} scale must use shape {(state_dim,)}, got {scale.shape}")
        if not torch.isfinite(scale).all() or bool((scale <= 1.0e-6).any()):
            raise ValueError("AFE target scales must be finite and greater than 1e-6")
        return scale

    def variant_name(self) -> str:
        parts = ["WanWorld"]
        if self.use_intervention_effect:
            parts.append("IE")
        if self.use_action_forcing_expert:
            parts.append("AFE")
        if getattr(self, "wan_backbone_init", "official") == "robot_pretrained":
            parts.append("Robot")
        return "+".join(parts)

    @staticmethod
    def _pair_metadata(example: dict) -> dict | None:
        metadata = example.get("intervention_pair")
        if metadata is None:
            return None
        if not isinstance(metadata, dict):
            raise TypeError("example['intervention_pair'] must be a dict")
        return metadata

    @classmethod
    def _is_intervention_pair_batch(cls, examples: List[dict]) -> bool:
        metadata = [cls._pair_metadata(example) for example in examples]
        pair_flags = [bool(item and item.get("is_pair", False)) for item in metadata]
        if not any(pair_flags):
            return False
        if len(examples) != 2 or not all(pair_flags):
            raise ValueError("Intervention pair steps require exactly two pair-marked samples")
        group_ids = [str(item.get("pair_group_id", "")) for item in metadata]
        if not group_ids[0] or group_ids[0] != group_ids[1]:
            raise ValueError(f"Intervention pair_group_id mismatch: {group_ids}")
        member_indices = [int(item.get("member_index", -1)) for item in metadata]
        if sorted(member_indices) != [0, 1]:
            raise ValueError(f"Intervention pair member_index must be [0, 1], got {member_indices}")
        return True

    @staticmethod
    def _future_latents(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 4 or tensor.shape[-3] <= 1:
            raise ValueError(
                f"Intervention Effect expects a condition latent slot and future slots, got {tuple(tensor.shape)}"
            )
        slices = [slice(None)] * tensor.ndim
        slices[-3] = slice(1, None)
        return tensor[tuple(slices)]

    @classmethod
    def _intervention_effect_statistics(
        cls,
        velocity_pred: torch.Tensor,
        velocity_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if velocity_pred.shape != velocity_target.shape or velocity_pred.shape[0] != 2:
            raise ValueError(
                "Intervention Effect requires matching BS2 velocity tensors, got "
                f"pred={tuple(velocity_pred.shape)} target={tuple(velocity_target.shape)}"
            )
        pred_effect = cls._future_latents(velocity_pred[0:1] - velocity_pred[1:2]).float()
        target_effect = cls._future_latents(velocity_target[0:1] - velocity_target[1:2]).float()
        error = pred_effect - target_effect
        unnormalized = error.square().mean()
        target_mse = target_effect.square().mean()
        pred_rms = pred_effect.square().mean().sqrt()
        target_rms = target_mse.sqrt()
        inverse_weight = torch.reciprocal(target_mse.detach() + cls.INTERVENTION_EFFECT_EPSILON).clamp(
            max=cls.INTERVENTION_MAX_INVERSE_WEIGHT
        )
        valid = (target_rms.detach() >= cls.INTERVENTION_MIN_TARGET_RMS).to(dtype=unnormalized.dtype)
        normalized = unnormalized * inverse_weight * valid
        cosine = F.cosine_similarity(
            pred_effect.flatten().unsqueeze(0),
            target_effect.flatten().unsqueeze(0),
            dim=1,
            eps=cls.INTERVENTION_EFFECT_EPSILON,
        ).squeeze(0)
        relative_error = unnormalized.sqrt() / (target_rms + cls.INTERVENTION_EFFECT_EPSILON)
        return {
            "loss": normalized,
            "loss_unnormalized": unnormalized,
            "relative_error": relative_error,
            "cosine": cosine,
            "pred_effect_rms": pred_rms,
            "target_effect_rms": target_rms,
            "inverse_weight": inverse_weight,
            "valid": valid,
        }

    @staticmethod
    def _empty_intervention_diagnostics(
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = reference.detach().new_zeros(())
        return {
            "intervention_effect/loss": zero,
            "intervention_effect/loss_unnormalized": zero,
            "intervention_effect/relative_error": zero,
            "intervention_effect/cosine": zero,
            "intervention_effect/pred_effect_rms": zero,
            "intervention_effect/target_effect_rms": zero,
            "intervention_effect/inverse_weight": zero,
            "intervention_effect/valid_fraction": zero,
            "intervention_effect/action_distance": zero,
            "intervention_effect/pair_fraction": zero,
        }

    @staticmethod
    def _parse_future_states(
        examples: List[dict],
        device: torch.device,
        *,
        required: bool,
    ) -> Optional[torch.Tensor]:
        if any("state_future" not in example or example["state_future"] is None for example in examples):
            if required:
                raise KeyError(
                    "WanWorld Action-Forcing Expert requires `state_future` in every "
                    "training example; set datasets.vla_data.include_future_state=true"
                )
            return None
        return torch.stack([torch.as_tensor(example["state_future"], dtype=torch.float32) for example in examples]).to(
            device
        )

    @staticmethod
    def _parse_future_state_masks(
        examples: List[dict],
        device: torch.device,
        state_future: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if state_future is None:
            return None
        present = ["state_future_mask" in example and example["state_future_mask"] is not None for example in examples]
        if not any(present):
            return torch.ones_like(state_future, dtype=torch.float32)
        if not all(present):
            raise KeyError("WanWorld requires `state_future_mask` for every sample or none")

        masks = []
        expected = tuple(state_future.shape[1:])
        for example in examples:
            mask = torch.as_tensor(example["state_future_mask"], dtype=torch.float32)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(expected[0], -1)
            if tuple(mask.shape) != expected:
                raise ValueError(f"expected state_future_mask {expected}, got {tuple(mask.shape)}")
            if not torch.isfinite(mask).all():
                raise ValueError("state_future_mask must be finite")
            if bool(((mask < 0.0) | (mask > 1.0)).any()):
                raise ValueError("state_future_mask values must be in [0, 1]")
            masks.append(mask)
        return torch.stack(masks).to(device)

    @staticmethod
    def _parse_current_states(
        examples: List[dict],
        device: torch.device,
        *,
        required: bool,
    ) -> Optional[torch.Tensor]:
        present = [example.get("state_current") is not None for example in examples]
        if not all(present):
            if required:
                raise KeyError("delta/disp AFE targets require `state_current` in every sample")
            return None
        current = torch.stack(
            [torch.as_tensor(example["state_current"], dtype=torch.float32) for example in examples]
        ).to(device)
        if current.ndim == 3 and current.shape[1] == 1:
            current = current[:, 0]
        return current

    @staticmethod
    def _masked_action_forcing_mse(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Action-Forcing prediction/target shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        if mask is None:
            return F.mse_loss(prediction.float(), target.float())
        if mask.shape != target.shape:
            raise ValueError(f"Action-Forcing mask/target shape mismatch: {tuple(mask.shape)} vs {tuple(target.shape)}")
        mask = mask.float()
        valid_per_sample = mask.sum(dim=(1, 2))
        if bool((valid_per_sample <= 0).any()):
            raise ValueError("Action-Forcing mask must keep at least one value per sample")
        squared_error = (prediction.float() - target.float()).square() * mask
        return (squared_error.sum(dim=(1, 2)) / valid_per_sample).mean()

    @staticmethod
    def _apply_action_forcing_pair_guard(
        raw_loss: torch.Tensor,
        *,
        is_pair: bool,
        enabled: bool,
    ) -> tuple[torch.Tensor, bool]:
        guarded = bool(is_pair and enabled)
        return raw_loss * (0.0 if guarded else 1.0), guarded

    def _select_future_state_targets(self, state_future: torch.Tensor) -> torch.Tensor:
        if state_future.ndim != 3 or state_future.shape[-1] != self.state_dim:
            raise ValueError(f"expected state_future [B,T,{self.state_dim}], got {tuple(state_future.shape)}")
        if state_future.shape[1] == self.FUTURE_FRAMES:
            return state_future
        indices = torch.as_tensor(
            [index - 1 for index in self.gen_future_indices],
            device=state_future.device,
            dtype=torch.long,
        )
        if int(indices.max()) >= state_future.shape[1]:
            raise ValueError(f"state_future length {state_future.shape[1]} is shorter than required")
        return state_future.index_select(1, indices)

    def _build_action_forcing_targets(
        self,
        state_future: torch.Tensor,
        state_current: Optional[torch.Tensor],
        state_future_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        future = self._select_future_state_targets(state_future)
        mask = self._select_future_state_targets(state_future_mask) if state_future_mask is not None else None
        if self.action_forcing_target_mode == "abs":
            return future, mask
        if state_current is None:
            raise KeyError("delta/disp AFE targets require state_current")
        if state_current.shape != (future.shape[0], self.state_dim):
            raise ValueError(
                f"expected state_current {(future.shape[0], self.state_dim)}, got {tuple(state_current.shape)}"
            )

        current = state_current[:, None].to(dtype=future.dtype)
        if self.action_forcing_target_mode == "disp":
            target = future - current
        else:
            target = torch.cat(
                [future[:, :1] - current, future[:, 1:] - future[:, :-1]],
                dim=1,
            )
            if mask is not None:
                mask = torch.cat(
                    [mask[:, :1], mask[:, 1:] * mask[:, :-1]],
                    dim=1,
                )
        scale = self._action_forcing_target_scale.to(device=future.device, dtype=future.dtype)
        return target / scale[None, None], mask

    def _training_video_latents(self, examples, current_images, future_images, device, is_pair):
        video = self._prepare_training_video(current_images, future_images, device)
        x0_video = self.wan.encode_video(video)
        condition_images = current_images[:1] if is_pair else current_images
        condition = self._prepare_condition_video(condition_images, device)
        x0_condition = self.wan.encode_video(condition)
        if is_pair:
            x0_condition = x0_condition.repeat((2,) + (1,) * (x0_video.ndim - 1))
        return x0_video, x0_condition

    def forward(
        self,
        examples: Optional[List[dict]] = None,
        *,
        collect_attention_mass: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        del kwargs
        if examples is None:
            raise ValueError("WanWorld requires examples")
        is_pair = self._is_intervention_pair_batch(examples)
        device = next(self.parameters()).device
        instructions, current_images, clean_actions, future_images = self._parse_examples(
            examples,
            device,
            require_future=True,
        )
        state_future = self._parse_future_states(
            examples,
            device,
            required=self.training and self.use_action_forcing_expert,
        )
        state_future_mask = self._parse_future_state_masks(
            examples,
            device,
            state_future,
        )
        state_current = self._parse_current_states(
            examples,
            device,
            required=self.training and self.use_action_forcing_expert and self.action_forcing_target_mode != "abs",
        )
        run_afe = self.use_action_forcing_expert and state_future is not None
        batch_size = len(examples)

        if is_pair:
            if instructions[0] != instructions[1]:
                raise ValueError("Intervention pair members must share the instruction")
            current_images = [current_images[0], current_images[0]]
            instructions = [instructions[0], instructions[0]]

        afe_prediction = None
        afe_target = None
        afe_mask = None
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            action_layers = self._encode_action_layers(clean_actions)
            x0_video, x0_condition = self._training_video_latents(
                examples, current_images, future_images, device, is_pair
            )
            text_embeddings = self._get_wan_text_embeddings(instructions, device)

            if is_pair:
                t_video = torch.ones(batch_size, device=device, dtype=torch.float32)
                noise_video = torch.randn_like(x0_video[:1]).repeat((2,) + (1,) * (x0_video.ndim - 1))
                x_t_video = noise_video.clone()
            else:
                t_video = (
                    torch.distributions.Beta(
                        self.video_beta_alpha,
                        self.video_beta_beta,
                    )
                    .sample((batch_size,))
                    .to(device)
                )
                noise_video = torch.randn_like(x0_video)
                sigma = t_video.view((batch_size,) + (1,) * (x0_video.ndim - 1)).type_as(x0_video)
                x_t_video = (1.0 - sigma) * x0_video + sigma * noise_video
            x_t_video = self._inject_condition_latent(x_t_video, x0_condition)
            velocity_target = noise_video - x0_video

            layer_callback = None
            layer_alignment_callback = None
            afe_holder: dict[str, torch.Tensor] = {}
            if run_afe:
                assert self.action_forcing_expert is not None
                afe_target, afe_mask = self._build_action_forcing_targets(
                    state_future,
                    state_current,
                    state_future_mask,
                )
                afe_holder["tokens"] = self.action_forcing_expert.init_query_tokens(
                    batch_size,
                    device=device,
                    dtype=x0_video.dtype,
                    timesteps=(t_video if self.action_forcing_token_timestep else None),
                )
                tap_to_block = {
                    layer_idx: block_idx for block_idx, layer_idx in enumerate(self.action_forcing_tap_layers)
                }

                def _run_afe_block(
                    block_idx: int,
                    context: torch.Tensor,
                    holder: dict[str, torch.Tensor],
                    attn_bias: Optional[torch.Tensor] = None,
                ) -> None:
                    def run_afe_layer(
                        tokens: torch.Tensor,
                        block_context: torch.Tensor,
                        current_block_idx: int = block_idx,
                        bias: Optional[torch.Tensor] = attn_bias,
                    ) -> torch.Tensor:
                        assert self.action_forcing_expert is not None
                        return self.action_forcing_expert.run_layer(
                            current_block_idx,
                            tokens,
                            block_context,
                            attn_bias=bias,
                        )

                    if self.training and torch.is_grad_enabled():
                        holder["tokens"] = checkpoint(
                            run_afe_layer,
                            holder["tokens"],
                            context,
                            use_reentrant=False,
                        )
                    else:
                        holder["tokens"] = run_afe_layer(holder["tokens"], context)

                if self.action_forcing_read_scope == "slot":

                    def layer_alignment_callback(
                        layer_idx: int,
                        video_hidden: torch.Tensor,
                        alignment,
                        holder: dict[str, torch.Tensor] = afe_holder,
                    ) -> None:
                        if layer_idx not in tap_to_block:
                            return
                        slot_context, attn_bias = build_slot_read_context(
                            video_hidden,
                            alignment.group_query_indices,
                            future_steps=self.FUTURE_FRAMES,
                        )
                        cached_bias = holder.get("slot_attn_bias")
                        if cached_bias is None or cached_bias.shape != attn_bias.shape:
                            holder["slot_attn_bias"] = attn_bias
                        else:
                            attn_bias = cached_bias
                        _run_afe_block(
                            tap_to_block[layer_idx],
                            slot_context,
                            holder,
                            attn_bias,
                        )

                else:

                    def layer_callback(
                        layer_idx: int,
                        video_hidden: torch.Tensor,
                        holder: dict[str, torch.Tensor] = afe_holder,
                    ) -> None:
                        if layer_idx not in tap_to_block:
                            return
                        _run_afe_block(
                            tap_to_block[layer_idx],
                            video_hidden,
                            holder,
                        )

            velocity_pred, diagnostics = self._video_velocity(
                x_t_video,
                t_video,
                text_embeddings,
                action_layers,
                collect_attention_mass=collect_attention_mass,
                layer_callback=layer_callback,
                layer_alignment_callback=layer_alignment_callback,
            )
            if run_afe:
                assert self.action_forcing_expert is not None
                afe_prediction = self.action_forcing_expert.predict(afe_holder["tokens"])

        loss_video, loss_video_condition, loss_video_full_unmasked = self._generation_velocity_losses(
            velocity_pred, velocity_target
        )
        loss = loss_video
        output = {
            "loss": loss,
            "loss_gen": loss_video,
            "loss_video": loss_video,
            "loss_video_condition": loss_video_condition,
            "loss_video_full_unmasked": loss_video_full_unmasked,
            **diagnostics,
        }

        if is_pair:
            effect = self._intervention_effect_statistics(
                velocity_pred,
                velocity_target,
            )
            if self.use_intervention_effect:
                loss = loss + self.intervention_effect_weight * effect["loss"]
            action_distance = (clean_actions[0].float() - clean_actions[1].float()).square().mean().sqrt()
            output.update(
                {
                    "intervention_effect/loss": effect["loss"].detach(),
                    "intervention_effect/loss_unnormalized": effect["loss_unnormalized"].detach(),
                    "intervention_effect/relative_error": effect["relative_error"].detach(),
                    "intervention_effect/cosine": effect["cosine"].detach(),
                    "intervention_effect/pred_effect_rms": effect["pred_effect_rms"].detach(),
                    "intervention_effect/target_effect_rms": effect["target_effect_rms"].detach(),
                    "intervention_effect/inverse_weight": effect["inverse_weight"].detach(),
                    "intervention_effect/valid_fraction": effect["valid"].detach(),
                    "intervention_effect/action_distance": action_distance.detach(),
                    "intervention_effect/pair_fraction": loss.new_tensor(1.0),
                }
            )
        else:
            output.update(self._empty_intervention_diagnostics(loss))

        if afe_prediction is not None and afe_target is not None:
            loss_afe_raw = self._masked_action_forcing_mse(
                afe_prediction,
                afe_target,
                afe_mask,
            )
            loss_afe, pair_guarded = self._apply_action_forcing_pair_guard(
                loss_afe_raw,
                is_pair=is_pair,
                enabled=self.action_forcing_pair_guard,
            )
            loss = loss + self.action_forcing_loss_weight * loss_afe
            output["loss_action_forcing"] = loss_afe
            output["action_forcing/loss"] = loss_afe.detach()
            output["action_forcing/loss_raw"] = loss_afe_raw.detach()
            output["action_forcing/pair_guarded_fraction"] = loss_afe.detach().new_tensor(float(pair_guarded))
            output["action_forcing/valid_fraction"] = (
                afe_mask.detach().float().mean() if afe_mask is not None else loss_afe.detach().new_ones(())
            )
            output["action_forcing/prediction_rms"] = afe_prediction.detach().float().square().mean().sqrt()
            output["action_forcing/target_rms"] = afe_target.detach().float().square().mean().sqrt()
            slot_bias = afe_holder.get("slot_attn_bias")
            if slot_bias is not None:
                output["action_forcing/slot_read_keys"] = slot_bias.detach().new_tensor(float(slot_bias.shape[1]))
                output["action_forcing/slot_allowed_keys_per_query"] = (
                    torch.isfinite(slot_bias.detach()).sum(dim=1).float().mean()
                )

        output["loss"] = loss
        return output

    def compute_loss(self, tag: str, batch, loss_scale: Optional[dict] = None):
        if tag != "vla":
            return None
        scale = (loss_scale or {}).get(tag, 1.0)
        output = self.forward(batch)
        self._last_training_metrics = {
            key: value.detach()
            for key, value in output.items()
            if key != "loss" and isinstance(value, torch.Tensor) and value.numel() == 1
        }
        return {"loss": output["loss"] * scale}

    def pop_training_metrics(self) -> dict[str, torch.Tensor]:
        metrics = self._last_training_metrics
        self._last_training_metrics = {}
        return metrics

    def inference_metadata(self) -> dict:
        metadata = super().inference_metadata()
        metadata.update(
            {
                "framework_variant": self.variant_name(),
                "use_intervention_effect": self.use_intervention_effect,
                "use_action_forcing_expert": self.use_action_forcing_expert,
                "action_forcing_num_layers": self.action_forcing_num_layers,
                "action_forcing_tap_layers": self.action_forcing_tap_layers,
                "action_forcing_learnable_query": self.action_forcing_learnable_query,
                "action_forcing_learnable_query_shared": self.action_forcing_learnable_query_shared,
                "action_forcing_token_timestep": self.action_forcing_token_timestep,
                "action_forcing_tap_band": self.action_forcing_tap_band,
                "action_forcing_read_scope": self.action_forcing_read_scope,
                "action_forcing_pair_guard": self.action_forcing_pair_guard,
                "action_forcing_target_mode": self.action_forcing_target_mode,
                "action_forcing_target_stats_path": self.action_forcing_target_stats_path or None,
                "wan_backbone_init": self.wan_backbone_init,
            }
        )
        return metadata
