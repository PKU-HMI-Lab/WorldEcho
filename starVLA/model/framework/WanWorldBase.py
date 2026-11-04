"""Shared video training and inference utilities for WanWorld.

Numerical action encoding and frame-aligned injection are supplied by the
WanWorld implementation subclasses.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

from starVLA.model.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.wan_backbone.wan_branch import WanBranch
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


class WanWorldBase(baseframework):
    """Action-conditioned, video-only flow-matching world model."""

    supports_world_model_eval = True
    ACTION_DIM = 20
    ACTION_TOKENS = 32
    FUTURE_FRAMES = 32
    NUM_WAN_LAYERS = 30
    GEN_HEIGHT = 256
    GEN_WIDTH = 320
    GEN_NUM_VIEWS = 3
    ATTENTION_MASS_LAYERS = (0, 14, 29)

    def _create_action_encoder(self, fw):
        raise NotImplementedError("WanWorld requires its numerical-action encoder")

    def _create_attention_injector(self):
        raise NotImplementedError("WanWorld requires frame-aligned action conditioning")

    def _wan_dit_checkpoint_override(self, fw) -> str | None:
        """Optional subclass hook for replacing only the initialized Wan DiT."""

        del fw
        return None

    def __init__(self, config=None, **kwargs) -> None:
        super().__init__()
        self.config = config
        fw = config.framework

        logger.info("Loading WanWorld Wan branch from %s", fw.wan_checkpoint)
        self.wan = WanBranch(
            checkpoint_dir=fw.wan_checkpoint,
            model_variant="ti2v-5B",
            freeze_dit=False,
            freeze_vae=True,
            freeze_t5=True,
            dit_checkpoint_override=self._wan_dit_checkpoint_override(fw),
        )
        self.action_encoder = self._create_action_encoder(fw)
        # Keep the baseline state-dict path for the original WanWorldBase.  Cross
        # variants use the same attribute even though their injector runs two
        # separate softmaxes.
        self.shared_attention = self._create_attention_injector()

        if self.wan.num_blocks != self.NUM_WAN_LAYERS:
            raise ValueError(f"WanWorld requires {self.NUM_WAN_LAYERS} Wan blocks, got {self.wan.num_blocks}")
        self.num_inference_timesteps = int(getattr(fw, "num_inference_timesteps", 20))
        if self.num_inference_timesteps <= 0:
            raise ValueError("framework.num_inference_timesteps must be positive")

        self.video_beta_alpha = 1.5
        self.video_beta_beta = 1.0
        self.gen_future_indices = tuple(range(1, self.FUTURE_FRAMES + 1))
        self.gen_multiview_mode = "view_dependent_3drope"

        total_frames = self.FUTURE_FRAMES + 1
        vae_t, vae_h, vae_w = self.wan.vae_stride
        _, patch_h, patch_w = self.wan.patch_size
        tokens_per_view = (
            ((total_frames - 1) // vae_t + 1)
            * (self.GEN_HEIGHT // vae_h)
            * (self.GEN_WIDTH // vae_w)
            // (patch_h * patch_w)
        )
        self.wan_seq_len = tokens_per_view * self.GEN_NUM_VIEWS
        if self.wan_seq_len != 2160:
            raise ValueError(f"WanWorld fixed video layout must produce 2160 tokens, got {self.wan_seq_len}")

        self.wan_text_embedding_cache = None
        self.wan.vae_model.eval()
        self.wan.t5_model.eval()
        cache_path = os.environ.get("WANWORLD_TEXT_EMBEDDING_CACHE_PATH", "")
        if cache_path:
            self._load_wan_text_embedding_cache(cache_path)

        logger.info(
            "%s initialized: action=[%d,%d], action_layers=%d, wan_layers=30, "
            "frames=1+32, views=3, resolution=320x256, video_tokens=2160, injector=%s",
            type(self).__name__,
            self.ACTION_TOKENS,
            self.ACTION_DIM,
            self.action_encoder.num_layers,
            type(self.shared_attention).__name__,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen VAE/T5 encoders stay deterministic during model training.
        self.wan.vae_model.eval()
        self.wan.t5_model.eval()
        return self

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _find_text_embedding_cache_files(path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        if not path.is_dir():
            raise FileNotFoundError(path)
        files = []
        seen = set()
        for pattern in (
            "*.pt",
            "derived/*_text_embeddings/*/tasks_text_embeddings.pt",
            "*/derived/*_text_embeddings/*/tasks_text_embeddings.pt",
            "*/*/derived/*_text_embeddings/*/tasks_text_embeddings.pt",
        ):
            for candidate in sorted(path.glob(pattern)):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(candidate)
        return files

    def _load_wan_text_embedding_cache(self, cache_path: str) -> None:
        cache_files = self._find_text_embedding_cache_files(Path(cache_path))
        if not cache_files:
            raise FileNotFoundError(f"No Wan text embedding cache found under {cache_path}")
        embeddings = {}
        for cache_file in cache_files:
            payload = torch.load(cache_file, map_location="cpu")
            cache_format = str(payload.get("format", ""))
            if not cache_format.endswith(
                (
                    "_wan_text_embedding_cache_v1",
                    "_wan_text_embedding_dataset_cache_v1",
                )
            ):
                raise ValueError(f"Unsupported Wan text embedding cache format in {cache_file}")
            for instruction, tensor in payload["embeddings"].items():
                if instruction in embeddings and not torch.equal(embeddings[instruction], tensor):
                    raise ValueError(f"Duplicate instruction has different embeddings in {cache_file}")
                embeddings[instruction] = tensor
        self.wan_text_embedding_cache = embeddings
        logger.info("Loaded WanWorld Wan text cache: entries=%d files=%d", len(embeddings), len(cache_files))

    def _get_wan_text_embeddings(self, instructions: list[str], device: torch.device):
        if self.wan_text_embedding_cache is None:
            return self.wan.encode_text(instructions)
        dtype = next(self.wan.net.text_embedding.parameters()).dtype
        missing = [instruction for instruction in instructions if instruction not in self.wan_text_embedding_cache]
        if missing:
            raise KeyError(f"WanWorld text cache is missing {len(missing)} instruction(s), first={missing[0]!r}")
        return [self.wan_text_embedding_cache[text].to(device=device, dtype=dtype) for text in instructions]

    @staticmethod
    def _parse_examples(examples: List[dict], device: torch.device, *, require_future: bool):
        if not examples:
            raise ValueError("WanWorld requires a non-empty examples batch")
        instructions = [str(example["lang"]) for example in examples]
        current_images = [example["image"] for example in examples]
        actions = torch.stack([torch.as_tensor(example["action"], dtype=torch.float32) for example in examples]).to(
            device
        )
        expected_action_shape = (len(examples), WanWorldBase.ACTION_TOKENS, WanWorldBase.ACTION_DIM)
        if tuple(actions.shape) != expected_action_shape:
            raise ValueError(f"WanWorld requires action shape {expected_action_shape}, got {tuple(actions.shape)}")
        future_images = None
        if require_future:
            future_images = [example["image_future"] for example in examples]
            lengths = [len(frames) for frames in future_images]
            if any(length != WanWorldBase.FUTURE_FRAMES for length in lengths):
                raise ValueError(
                    f"WanWorld requires exactly {WanWorldBase.FUTURE_FRAMES} future frames per sample, got {lengths}"
                )
        return instructions, current_images, actions, future_images

    @staticmethod
    def _normalize_views(frame_or_views: Any) -> list:
        views = list(frame_or_views) if isinstance(frame_or_views, (list, tuple)) else [frame_or_views]
        if len(views) != WanWorldBase.GEN_NUM_VIEWS:
            raise ValueError(f"WanWorld requires exactly 3 HLR views, got {len(views)}")
        return views

    @staticmethod
    def _image_to_tensor(image: Any) -> torch.Tensor:
        pil_image = image if isinstance(image, Image.Image) else to_pil_preserve(image)
        return to_tensor(pil_image.resize((WanWorldBase.GEN_WIDTH, WanWorldBase.GEN_HEIGHT)))

    def _frame_to_multiview_tensor(self, frame_or_views: Any) -> torch.Tensor:
        return torch.stack([self._image_to_tensor(view) for view in self._normalize_views(frame_or_views)], dim=0)

    def _prepare_training_video(self, current_images, future_images, device: torch.device) -> torch.Tensor:
        samples = []
        for current, future in zip(current_images, future_images, strict=True):
            frames = [current, *future]
            samples.append(torch.stack([self._frame_to_multiview_tensor(frame) for frame in frames], dim=2))
        return torch.stack(samples).to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0

    def _prepare_condition_video(self, current_images, device: torch.device) -> torch.Tensor:
        samples = [self._frame_to_multiview_tensor(current).unsqueeze(2) for current in current_images]
        return torch.stack(samples).to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0

    @staticmethod
    def _inject_condition_latent(latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        latent[:, ..., :1, :, :] = condition[:, ..., :1, :, :]
        return latent

    @staticmethod
    def _generation_velocity_losses(
        velocity_pred: torch.Tensor,
        velocity_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if velocity_pred.shape != velocity_target.shape:
            raise ValueError(
                "generation velocity tensors must have matching shapes, got "
                f"pred={tuple(velocity_pred.shape)} target={tuple(velocity_target.shape)}"
            )
        if velocity_pred.ndim < 4 or velocity_pred.shape[-3] <= 1:
            raise ValueError(
                "generation velocity loss requires one condition latent and future latents, "
                f"got {tuple(velocity_pred.shape)}"
            )
        future_loss = F.mse_loss(
            velocity_pred[..., 1:, :, :].float(),
            velocity_target[..., 1:, :, :].float(),
        )
        with torch.no_grad():
            condition_loss = F.mse_loss(
                velocity_pred[..., :1, :, :].float(),
                velocity_target[..., :1, :, :].float(),
            )
            full_unmasked_loss = F.mse_loss(velocity_pred.float(), velocity_target.float())
        return future_loss, condition_loss, full_unmasked_loss

    @staticmethod
    def _decoded_video_to_numpy_rgb(video: torch.Tensor) -> np.ndarray:
        video = ((video.detach().float().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
        if video.ndim != 6:
            raise ValueError(f"WanWorld expects decoded [B,N,3,T,H,W] video, got {tuple(video.shape)}")
        return (video.permute(0, 1, 3, 4, 5, 2).numpy() * 255.0).round().astype(np.uint8)

    # ------------------------------------------------------------------
    # Action and video branches
    # ------------------------------------------------------------------

    def _encode_action_layers(self, clean_actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        action_layers = tuple(self.action_encoder(clean_actions))
        if len(action_layers) != self.NUM_WAN_LAYERS:
            raise RuntimeError(
                f"WanWorld action encoder must return {self.NUM_WAN_LAYERS} layer outputs, got {len(action_layers)}"
            )
        return action_layers

    def _video_velocity(self, *args, **kwargs):
        raise NotImplementedError("WanWorld requires the frame-aligned video velocity implementation")

    # ------------------------------------------------------------------
    # Training and evaluation
    # ------------------------------------------------------------------

    def forward(
        self,
        examples: Optional[List[dict]] = None,
        *,
        collect_attention_mass: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        instructions, current_images, clean_actions, future_images = self._parse_examples(
            examples, device, require_future=True
        )
        batch_size = len(examples)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            action_layers = self._encode_action_layers(clean_actions)
            video = self._prepare_training_video(current_images, future_images, device)
            x0_video = self.wan.encode_video(video)
            condition_video = self._prepare_condition_video(current_images, device)
            x0_condition = self.wan.encode_video(condition_video)
            text_embeddings = self._get_wan_text_embeddings(instructions, device)

            t_video = (
                torch.distributions.Beta(self.video_beta_alpha, self.video_beta_beta).sample((batch_size,)).to(device)
            )
            noise_video = torch.randn_like(x0_video)
            sigma = t_video.view((batch_size,) + (1,) * (x0_video.ndim - 1)).type_as(x0_video)
            x_t_video = (1.0 - sigma) * x0_video + sigma * noise_video
            x_t_video = self._inject_condition_latent(x_t_video, x0_condition)
            velocity_target = noise_video - x0_video
            velocity_pred, diagnostics = self._video_velocity(
                x_t_video,
                t_video,
                text_embeddings,
                action_layers,
                collect_attention_mass=collect_attention_mass,
            )

        loss_video, loss_video_condition, loss_video_full_unmasked = self._generation_velocity_losses(
            velocity_pred, velocity_target
        )
        return {
            "loss": loss_video,
            "loss_gen": loss_video,
            "loss_video": loss_video,
            "loss_video_condition": loss_video_condition,
            "loss_video_full_unmasked": loss_video_full_unmasked,
            **diagnostics,
        }

    @torch.no_grad()
    def evaluate_world_model(self, examples: List[dict]) -> dict[str, torch.Tensor]:
        return self.forward(examples, collect_attention_mass=True)

    def compute_loss(self, tag: str, batch, loss_scale: Optional[dict] = None):
        """Unified-trainer entry point with exactly one backpropagated loss."""
        if tag != "vla":
            return None
        scale = (loss_scale or {}).get(tag, 1.0)
        return {"loss": self.forward(batch)["loss"] * scale}

    # ------------------------------------------------------------------
    # Video-only inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_video(
        self,
        examples: List[dict],
        *,
        num_steps: Optional[int] = None,
        seed: int = 0,
        return_numpy: bool = True,
        **kwargs,
    ) -> dict:
        num_steps = self.num_inference_timesteps if num_steps is None else int(num_steps)
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        device = next(self.parameters()).device
        instructions, current_images, clean_actions, _ = self._parse_examples(examples, device, require_future=False)
        batch_size = len(examples)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            # Action features are independent of video timestep and are cached
            # once for the whole denoising trajectory.
            action_layers = self._encode_action_layers(clean_actions)
            condition_video = self._prepare_condition_video(current_images, device)
            x0_condition = self.wan.encode_video(condition_video)
            text_embeddings = self._get_wan_text_embeddings(instructions, device)

            latent_shape = (
                batch_size,
                self.GEN_NUM_VIEWS,
                x0_condition.shape[2],
                (self.FUTURE_FRAMES // self.wan.vae_stride[0]) + 1,
                self.GEN_HEIGHT // self.wan.vae_stride[1],
                self.GEN_WIDTH // self.wan.vae_stride[2],
            )
            generator = torch.Generator(device=device).manual_seed(seed)
            video_latent = torch.randn(
                latent_shape,
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            video_latent = self._inject_condition_latent(video_latent, x0_condition)
            timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
            dt = 1.0 / num_steps
            for step_idx in range(num_steps):
                t_video = timesteps[step_idx].expand(batch_size)
                velocity, _ = self._video_velocity(
                    video_latent,
                    t_video,
                    text_embeddings,
                    action_layers,
                    collect_attention_mass=False,
                )
                video_latent = video_latent - velocity * dt
                video_latent = self._inject_condition_latent(video_latent, x0_condition)

            decoded = self.wan.decode_video(video_latent)

        output = {
            "video": decoded,
            "future_video": decoded[:, :, :, 1:, :, :],
        }
        if return_numpy:
            generated = self._decoded_video_to_numpy_rgb(decoded)
            output["generated_video"] = generated
            output["generated_future_video"] = generated[:, :, 1:, :, :, :]
        return output

    def forward_wm(self, examples: List[dict], **kwargs) -> dict:
        """Stable world-model inference alias used by downstream probes."""
        return self.predict_video(examples, **kwargs)

    def inference(self, examples: List[dict], **kwargs) -> dict:
        return self.predict_video(examples, **kwargs)

    def inference_metadata(self) -> dict[str, int]:
        return {
            "action_dim": self.ACTION_DIM,
            "action_chunk_size": self.ACTION_TOKENS,
            "num_future_frames": self.FUTURE_FRAMES,
            "total_video_frames": self.FUTURE_FRAMES + 1,
            "gen_height": self.GEN_HEIGHT,
            "gen_width": self.GEN_WIDTH,
            "gen_num_views": self.GEN_NUM_VIEWS,
            "wan_seq_len": self.wan_seq_len,
        }
