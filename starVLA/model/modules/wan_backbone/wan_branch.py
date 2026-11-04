# Wan2.2-TI2V-5B branch wrapper: reuses the official third_party/Wan2.2 source
# directly, loaded via sys.path injection. The sys.path / wan package stub is set
# up in wan_backbone/__init__.py.

import os
import math
from pathlib import Path

import torch
import torch.nn as nn
from starVLA.model.modules.wan_backbone.rank_serial import run_rank_serial as _run_rank_serial
from safetensors import safe_open
from safetensors.torch import load_model as load_safetensors_model

from wan.configs import WAN_CONFIGS
from wan.modules.attention import flash_attention
from wan.modules.model import WanModel, rope_apply, sinusoidal_embedding_1d
from wan.modules.vae2_2 import Wan2_2_VAE


def validate_dit_checkpoint_schema(model: nn.Module, checkpoint_path: str | os.PathLike) -> None:
    """Fail closed unless a single-file safetensors checkpoint exactly matches ``model``."""

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Wan DiT override checkpoint is missing: {path}")
    if path.suffix != ".safetensors":
        raise ValueError(f"Wan DiT override must be a .safetensors file, got: {path}")

    model_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    with safe_open(path, framework="pt", device="cpu") as handle:
        checkpoint_keys = set(handle.keys())
        model_keys = set(model_shapes)
        missing = sorted(model_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - model_keys)
        if missing or unexpected:
            raise ValueError(
                "Wan DiT override key mismatch: "
                f"missing={missing[:5]} ({len(missing)} total), "
                f"unexpected={unexpected[:5]} ({len(unexpected)} total)"
            )
        shape_mismatches = []
        for name in sorted(model_keys):
            checkpoint_shape = tuple(handle.get_slice(name).get_shape())
            if checkpoint_shape != model_shapes[name]:
                shape_mismatches.append((name, model_shapes[name], checkpoint_shape))
        if shape_mismatches:
            raise ValueError(
                "Wan DiT override shape mismatch: " f"first={shape_mismatches[0]}, total={len(shape_mismatches)}"
            )


def load_dit_checkpoint_override(model: nn.Module, checkpoint_path: str | os.PathLike) -> None:
    """Strictly overlay a compatible robot-pretrained Wan DiT checkpoint."""

    validate_dit_checkpoint_schema(model, checkpoint_path)
    missing, unexpected = load_safetensors_model(
        model,
        checkpoint_path,
        strict=True,
        device="cpu",
    )
    if missing or unexpected:
        raise RuntimeError(
            "strict Wan DiT override unexpectedly returned unmatched keys: "
            f"missing={missing}, unexpected={unexpected}"
        )


@torch.amp.autocast("cuda", enabled=False)
def rope_apply_view_dependent_3d(x, token_metadata, freqs):
    """Apply Wan 3D RoPE to token-concatenated multi-view latents.

    MotuBrain-style multiview keeps each camera view VAE-encoded separately,
    concatenates view tokens, and offsets only spatial RoPE coordinates by view.
    Temporal indices are shared across views.
    """
    n, c = x.size(2), x.size(3) // 2
    freqs_t, freqs_h, freqs_w = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    view_grid_sizes = token_metadata["view_grid_sizes"]
    view_offsets = token_metadata["view_offsets"]

    output = []
    for sample_idx in range(x.shape[0]):
        sample_chunks = []
        cursor = 0
        for view_idx, (f, h, w) in enumerate(view_grid_sizes[sample_idx].tolist()):
            seq_len = int(f) * int(h) * int(w)
            h_offset, w_offset = [int(v) for v in view_offsets[sample_idx, view_idx].tolist()]
            if int(f) > freqs_t.shape[0]:
                raise ValueError(f"3D RoPE temporal index overflow: f={f}, freqs_t={freqs_t.shape[0]}")
            if h_offset + int(h) > freqs_h.shape[0]:
                raise ValueError(
                    "3D RoPE height index overflow for view-dependent offsets: "
                    f"h_offset={h_offset}, h={h}, freqs_h={freqs_h.shape[0]}"
                )
            if w_offset + int(w) > freqs_w.shape[0]:
                raise ValueError(
                    "3D RoPE width index overflow for view-dependent offsets: "
                    f"w_offset={w_offset}, w={w}, freqs_w={freqs_w.shape[0]}"
                )

            x_i = torch.view_as_complex(
                x[sample_idx, cursor : cursor + seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
            )
            freqs_i = torch.cat(
                [
                    freqs_t[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    freqs_h[h_offset : h_offset + h].view(1, h, 1, -1).expand(f, h, w, -1),
                    freqs_w[w_offset : w_offset + w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            ).reshape(seq_len, 1, -1)
            sample_chunks.append(torch.view_as_real(x_i * freqs_i).flatten(2))
            cursor += seq_len

        if cursor < x.shape[1]:
            sample_chunks.append(x[sample_idx, cursor:])
        output.append(torch.cat(sample_chunks, dim=0))
    return torch.stack(output).float()


class WanBranch(nn.Module):
    """Wan2.2-TI2V-5B gen branch wrapper.

    - DiT (`self.net`): WanModel, 30 layers
    - VAE (`self.vae_model`): Wan2_2_VAE.model, an inner nn.Module
    - T5 (`self.t5_model`): UMT5 encoder.model, an inner nn.Module
    - The outer wrappers (`self._vae_wrapper` / `self._t5_wrapper`) are plain
      classes that only forward encode/decode calls; they are not nn.Modules
      and do not participate in state_dict / parameters

    Freeze policy:
      freeze_dit (default False), freeze_vae (default True), freeze_t5 (default True)
    """

    def __init__(
        self,
        checkpoint_dir: str,
        model_variant: str = "ti2v-5B",
        freeze_dit: bool = False,
        freeze_vae: bool = True,
        freeze_t5: bool = True,
        device: str = "cuda",
        dit_checkpoint_override: str | None = None,
    ):
        super().__init__()

        cfg = WAN_CONFIGS[model_variant]
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir

        # T5 text encoder (outer wrapper is a plain class; inner model is an nn.Module)
        # Import at construction: upstream class defaults query CUDA during import.
        from wan.modules.t5 import T5EncoderModel

        self._t5_wrapper = _run_rank_serial(
            lambda: T5EncoderModel(
                text_len=cfg.text_len,
                dtype=cfg.t5_dtype,
                device=torch.device("cpu"),
                checkpoint_path=os.path.join(checkpoint_dir, cfg.t5_checkpoint),
                tokenizer_path=os.path.join(checkpoint_dir, cfg.t5_tokenizer),
            )
        )
        self.t5_model = self._t5_wrapper.model
        self.t5_tokenizer = self._t5_wrapper.tokenizer

        # VAE
        self._vae_wrapper = _run_rank_serial(
            lambda: Wan2_2_VAE(
                vae_pth=os.path.join(checkpoint_dir, cfg.vae_checkpoint),
                device=torch.device(device),
            )
        )
        self.vae_model = self._vae_wrapper.model

        # DiT.  A robot-pretrained override replaces only the DiT tensors; the
        # official directory remains the source of architecture, T5 and VAE.
        def load_dit():
            net = WanModel.from_pretrained(checkpoint_dir)
            if dit_checkpoint_override:
                load_dit_checkpoint_override(net, dit_checkpoint_override)
            return net

        self.net = _run_rank_serial(load_dit)
        self.net.to(device=device, dtype=cfg.param_dtype)
        self.dit_checkpoint_override = str(dit_checkpoint_override or "")

        # Dimension metadata (for shared-attn / framework use)
        self.num_blocks = cfg.num_layers  # 30
        self.hidden_size = cfg.dim  # 3072
        self.num_heads = cfg.num_heads  # 24
        self.head_dim = cfg.dim // cfg.num_heads  # 128
        self.patch_size = cfg.patch_size  # (1, 2, 2)
        self.vae_stride = cfg.vae_stride  # (T, H, W) compression ratio = (4, 16, 16)
        self.text_len = cfg.text_len  # 512

        self.t5_model.requires_grad_(not freeze_t5)
        self.vae_model.requires_grad_(not freeze_vae)
        self.net.requires_grad_(not freeze_dit)

    # =====================================================================
    # Text encoding
    # =====================================================================

    @torch.no_grad()
    def encode_text(self, prompts):
        """Encode text into UMT5 embeddings.

        Args:
            prompts: list[str], length B

        Returns:
            list[Tensor[L_i, 4096]], variable length; each entry has length
            equal to that prompt's token count. The forward entry point pads
            to text_len and then runs self.net.text_embedding.
        """
        device = next(self.t5_model.parameters()).device
        return self._t5_wrapper(prompts, device)

    # =====================================================================
    # VAE encode/decode
    # =====================================================================

    @torch.no_grad()
    def encode_video(self, videos):
        """Encode videos into latents.

        Args:
            videos: Tensor[B, 3, T, H, W], range [-1, 1],
                    or a variable-length list[Tensor[3, T, H, W]]

        Returns:
            Tensor[B, 48, T_lat, H_lat, W_lat]
        """
        multiview_shape = None
        if isinstance(videos, torch.Tensor) and videos.dim() == 6:
            bsz, n_views = videos.shape[:2]
            multiview_shape = (bsz, n_views)
            videos = videos.reshape(bsz * n_views, *videos.shape[2:])
        if isinstance(videos, torch.Tensor):
            video_list = [videos[i] for i in range(videos.shape[0])]
        else:
            video_list = videos
        latents = self._vae_wrapper.encode(video_list)
        latents = torch.stack(latents, dim=0)
        if multiview_shape is not None:
            return latents.view(*multiview_shape, *latents.shape[1:])
        return latents

    @torch.no_grad()
    def decode_video(self, latents):
        """Decode latents back into videos.

        Args:
            latents: Tensor[B, 48, T_lat, H_lat, W_lat]

        Returns:
            Tensor[B, 3, T, H, W], range [-1, 1]
        """
        multiview_shape = None
        if isinstance(latents, torch.Tensor) and latents.dim() == 6:
            bsz, n_views = latents.shape[:2]
            multiview_shape = (bsz, n_views)
            latents = latents.reshape(bsz * n_views, *latents.shape[2:])
        if isinstance(latents, torch.Tensor):
            latent_list = [latents[i] for i in range(latents.shape[0])]
        else:
            latent_list = latents
        videos = self._vae_wrapper.decode(latent_list)
        videos = torch.stack(videos, dim=0)
        if multiview_shape is not None:
            return videos.view(*multiview_shape, *videos.shape[1:])
        return videos

    # =====================================================================
    # DiT full forward
    # =====================================================================

    def forward_full(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps: torch.Tensor,
        context,
        seq_len: int,
    ) -> torch.Tensor:
        """Full DiT forward; directly wraps self.net.forward (WanModel.forward).

        Args:
            x_B_C_T_H_W: (B, 48, T_lat, H_lat, W_lat) latent
            timesteps: (B,) or (B, seq_len) timesteps
            context: list[Tensor[L_i, 4096]] T5 text embeddings
            seq_len: maximum sequence length (T_lat // pT * H_lat // pH * W_lat // pW)

        Returns:
            list[Tensor[48, T_lat, H_lat, W_lat]]
        """
        x_list = [x_B_C_T_H_W[i] for i in range(x_B_C_T_H_W.shape[0])]
        with torch.amp.autocast("cuda", dtype=self.cfg.param_dtype):
            return self.net(x_list, t=timesteps, context=context, seq_len=seq_len)

    # =====================================================================
    # DiT per-layer forward: decomposes WanAttentionBlock.forward to expose
    # the q/k/v and gating interfaces; numerically torch.allclose with
    # forward_full.
    # =====================================================================

    def prepare_tokens(
        self,
        x_B_C_T_H_W: torch.Tensor,
        seq_len: int,
        multiview_mode: str | None = None,
        return_token_metadata: bool = False,
    ):
        """patch_embed + take grid_sizes + flatten + pad to seq_len.

        Returns:
            x:           [B, seq_len, dim]
            grid_sizes:  [B, 3] = (F_lat // pT, H_lat // pH, W_lat // pW)
            seq_lens:    [B] number of actually valid tokens
        """
        if x_B_C_T_H_W.dim() == 6:
            if multiview_mode != "view_dependent_3drope":
                raise ValueError(
                    "6D multiview Wan latents require multiview_mode='view_dependent_3drope', " f"got {multiview_mode!r}"
                )
            bsz, n_views = x_B_C_T_H_W.shape[:2]
            sample_tokens = []
            view_grid_sizes = []
            view_offsets = []
            for sample_idx in range(bsz):
                tokens_per_view = []
                grids_per_view = []
                offsets_per_view = []
                h_offset = 0
                w_offset = 0
                for view_idx in range(n_views):
                    u = self.net.patch_embedding(x_B_C_T_H_W[sample_idx, view_idx].unsqueeze(0))
                    grid = torch.tensor(u.shape[2:], dtype=torch.long, device=u.device)
                    grids_per_view.append(grid)
                    offsets_per_view.append(torch.tensor([h_offset, w_offset], dtype=torch.long, device=u.device))
                    h_offset += int(grid[1].item())
                    w_offset += int(grid[2].item())
                    tokens_per_view.append(u.flatten(2).transpose(1, 2))
                sample_tokens.append(torch.cat(tokens_per_view, dim=1))
                view_grid_sizes.append(torch.stack(grids_per_view, dim=0))
                view_offsets.append(torch.stack(offsets_per_view, dim=0))

            seq_lens = torch.tensor([u.size(1) for u in sample_tokens], dtype=torch.long, device=sample_tokens[0].device)
            if int(seq_lens.max().item()) > seq_len:
                raise ValueError(f"multiview Wan token length {int(seq_lens.max().item())} exceeds seq_len={seq_len}")
            x = torch.cat(
                [torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in sample_tokens],
                dim=0,
            )
            token_metadata = {
                "view_grid_sizes": torch.stack(view_grid_sizes, dim=0),
                "view_offsets": torch.stack(view_offsets, dim=0),
                "view_count": n_views,
            }
            grid_sizes = token_metadata["view_grid_sizes"][:, 0, :]
            if return_token_metadata:
                return x, grid_sizes, seq_lens, token_metadata
            return x, grid_sizes, seq_lens

        x_list = [x_B_C_T_H_W[i] for i in range(x_B_C_T_H_W.shape[0])]
        x_list = [self.net.patch_embedding(u.unsqueeze(0)) for u in x_list]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long, device=u.device) for u in x_list])
        x_list = [u.flatten(2).transpose(1, 2) for u in x_list]
        seq_lens = torch.tensor([u.size(1) for u in x_list], dtype=torch.long, device=x_list[0].device)
        assert seq_lens.max() <= seq_len
        x = torch.cat([torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x_list])
        if return_token_metadata:
            return x, grid_sizes, seq_lens, None
        return x, grid_sizes, seq_lens

    def prepare_text_emb(self, context):
        """text_embedding stack: list[Tensor[L_i, 4096]] -> [B, text_len, dim]."""
        return self.net.text_embedding(
            torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context])
        )

    def get_time_embedding(self, t: torch.Tensor, seq_len: int):
        """sinusoidal -> time_embedding -> time_projection.

        Args:
            t: (B,) or (B, seq_len). (B,) is internally expanded to (B, seq_len).
            seq_len: padded sequence length consistent with prepare_tokens

        Returns:
            e:  [B, seq_len, dim]      (fp32) — for the final head
            e0: [B, seq_len, 6, dim]   (fp32) — per-layer modulation
        """
        if t.dim() == 1:
            t = t[:, None].expand(t.size(0), seq_len)
        with torch.amp.autocast("cuda", dtype=torch.float32):
            bt = t.size(0)
            t_flat = t.flatten()
            e = self.net.time_embedding(
                sinusoidal_embedding_1d(self.net.freq_dim, t_flat).unflatten(0, (bt, seq_len)).float()
            )
            e0 = self.net.time_projection(e).unflatten(2, (6, self.net.dim))
        return e, e0

    def get_rope_freqs(self):
        """Return self.net.freqs, automatically synced to the patch_embedding device."""
        device = self.net.patch_embedding.weight.device
        if self.net.freqs.device != device:
            self.net.freqs = self.net.freqs.to(device)
        return self.net.freqs

    def compute_self_attn_qkv(
        self,
        layer_idx: int,
        x: torch.Tensor,
        e0: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        token_metadata=None,
        action_modulation: torch.Tensor | None = None,
        video_action_groups: torch.Tensor | None = None,
    ):
        """In-layer modulation chunk + norm1 + Q/K/V projection + RoPE.

        Args:
            x:  [B, L, dim]   layer input
            e0: [B, L, 6, dim] (fp32)  modulation embedding
            grid_sizes: [B, 3]
            freqs: rope freqs (from get_rope_freqs)
            action_modulation: optional [B, G, 6, dim] frame-aligned action
                shift/scale/gate deltas.  G is the number of future latent
                slots and does not include the current conditioning slot.
            video_action_groups: optional [B, L] mapping from each video token
                to an action group in [0, G), or -1 for tokens that must not
                receive action modulation.

        Returns:
            q, k, v:   [B, L, num_heads, head_dim]  q/k with RoPE applied
            e_chunks:  tuple of 6, each [B, L, 1, dim] (fp32)
                       [0..2]: shift1, scale1, gate1 (self-attn)
                       [3..5]: shift2, scale2, gate2 (FFN)
        """
        block = self.net.blocks[layer_idx]
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim

        with torch.amp.autocast("cuda", dtype=torch.float32):
            modulation = block.modulation.unsqueeze(0) + e0
            if action_modulation is not None or video_action_groups is not None:
                if action_modulation is None or video_action_groups is None:
                    raise ValueError("action_modulation and video_action_groups must be provided together")
                if action_modulation.ndim != 4 or action_modulation.shape[0] != b:
                    raise ValueError("action_modulation must use [B, G, 6, D], got " f"{tuple(action_modulation.shape)}")
                if action_modulation.shape[2:] != (6, self.hidden_size):
                    raise ValueError(
                        "action_modulation trailing dimensions must equal "
                        f"(6, {self.hidden_size}), got {tuple(action_modulation.shape[2:])}"
                    )
                if video_action_groups.shape != (b, s):
                    raise ValueError(
                        f"video_action_groups must use shape {(b, s)}, got " f"{tuple(video_action_groups.shape)}"
                    )
                group_count = action_modulation.size(1)
                if group_count <= 0:
                    raise ValueError("action_modulation must contain at least one future group")
                if torch.any(video_action_groups < -1) or torch.any(video_action_groups >= group_count):
                    raise ValueError("video_action_groups entries must be -1 or valid action group indices")
                # ``modulation`` already has the unavoidable Wan token shape
                # [B, L, 6, D]. Add the compact [B, G, 6, D] action deltas one
                # group at a time instead of materializing another full-size
                # token tensor, which would cost hundreds of MiB at BS2.
                for sample_idx in range(b):
                    for group_idx in range(group_count):
                        token_indices = torch.where(video_action_groups[sample_idx] == group_idx)[0]
                        if token_indices.numel() == 0:
                            raise ValueError(
                                f"video_action_groups sample {sample_idx} has no tokens " f"for future group {group_idx}"
                            )
                        modulation[sample_idx, token_indices] = (
                            modulation[sample_idx, token_indices] + action_modulation[sample_idx, group_idx]
                        )
            e_chunks = modulation.chunk(6, dim=2)

        sa = block.self_attn
        normed = block.norm1(x).float() * (1 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2)
        q = sa.norm_q(sa.q(normed)).view(b, s, n, d)
        k = sa.norm_k(sa.k(normed)).view(b, s, n, d)
        v = sa.v(normed).view(b, s, n, d)

        if token_metadata is None:
            q = rope_apply(q, grid_sizes, freqs)
            k = rope_apply(k, grid_sizes, freqs)
        else:
            q = rope_apply_view_dependent_3d(q, token_metadata, freqs)
            k = rope_apply_view_dependent_3d(k, token_metadata, freqs)

        return q, k, v, e_chunks

    def compute_self_attn_output(
        self,
        layer_idx: int,
        x: torch.Tensor,
        attn_out: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """attn_out (flash_attention output) goes through self_attn.o + gated residual.

        Args:
            x:        [B, L, dim] layer input (x before modification)
            attn_out: [B, L, num_heads, head_dim]
            gate:     [B, L, 1, dim] (fp32) = e_chunks[2]
        """
        sa = self.net.blocks[layer_idx].self_attn
        y = sa.o(attn_out.flatten(2))
        with torch.amp.autocast("cuda", dtype=torch.float32):
            x = x + y * gate.squeeze(2)
        return x

    def run_self_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Run the native Wan video self-attention kernel."""

        return flash_attention(
            q=q,
            k=k,
            v=v,
            k_lens=seq_lens,
            window_size=self.net.blocks[layer_idx].self_attn.window_size,
        )

    def compute_cross_attn(
        self,
        layer_idx: int,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens=None,
    ) -> torch.Tensor:
        """Native Wan cross-attn: no modulation, plain residual.

        Args:
            x: [B, L, dim]
            context: [B, text_len, dim]  (already prepare_text_emb'd)
        """
        block = self.net.blocks[layer_idx]
        return x + block.cross_attn(block.norm3(x), context, context_lens)

    def compute_ffn(
        self,
        layer_idx: int,
        x: torch.Tensor,
        e_chunks,
    ) -> torch.Tensor:
        """FFN modulation + gated residual, reusing e_chunks[3..5]."""
        block = self.net.blocks[layer_idx]
        normed = block.norm2(x).float() * (1 + e_chunks[4].squeeze(2)) + e_chunks[3].squeeze(2)
        y = block.ffn(normed)
        with torch.amp.autocast("cuda", dtype=torch.float32):
            x = x + y * e_chunks[5].squeeze(2)
        return x

    def run_independent_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        e0: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        seq_lens: torch.Tensor,
        context: torch.Tensor,
        token_metadata=None,
    ) -> torch.Tensor:
        """Run one native Wan block without cross-branch shared attention."""
        q, k, v, e_chunks = self.compute_self_attn_qkv(
            layer_idx,
            x,
            e0,
            grid_sizes,
            freqs,
            token_metadata=token_metadata,
        )
        attn_out = self.run_self_attention(layer_idx, q, k, v, seq_lens)
        x = self.compute_self_attn_output(layer_idx, x, attn_out, e_chunks[2])
        x = self.compute_cross_attn(layer_idx, x, context, context_lens=None)
        return self.compute_ffn(layer_idx, x, e_chunks)

    def apply_final_layer(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """head: norm + 2-chunk modulation + linear, outputting patch dims."""
        return self.net.head(x, e)

    def unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor, token_metadata=None):
        """unpatchify: [B, L, out_dim*prod(patch_size)] -> list[Tensor[out_dim, F, H, W]]."""
        if token_metadata is not None:
            out = []
            view_grid_sizes = token_metadata["view_grid_sizes"]
            for sample_idx in range(x.shape[0]):
                cursor = 0
                views = []
                for grid in view_grid_sizes[sample_idx]:
                    seq_len = int(math.prod([int(v) for v in grid.tolist()]))
                    views.append(self.net.unpatchify([x[sample_idx, cursor : cursor + seq_len]], grid.unsqueeze(0))[0])
                    cursor += seq_len
                out.append(torch.stack(views, dim=0))
            return out
        return self.net.unpatchify(x, grid_sizes)

    def forward_layerwise(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps: torch.Tensor,
        context,
        seq_len: int,
    ):
        """Per-layer forward; numerically torch.allclose with forward_full. Same argument signature."""
        with torch.amp.autocast("cuda", dtype=self.cfg.param_dtype):
            x, grid_sizes, seq_lens = self.prepare_tokens(x_B_C_T_H_W, seq_len)
            ctx = self.prepare_text_emb(context)
            e, e0 = self.get_time_embedding(timesteps, seq_len)
            freqs = self.get_rope_freqs()

            for i in range(self.num_blocks):
                x = self.run_independent_layer(i, x, e0, grid_sizes, freqs, seq_lens, ctx)

            x = self.apply_final_layer(x, e)
            x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]
