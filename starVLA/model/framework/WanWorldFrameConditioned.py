"""Shared implementation for frame-aligned WanWorldLite injection variants."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.utils.checkpoint import checkpoint

from starVLA.model.framework.WanWorldLite import WanWorldLite
from starVLA.model.modules.wanworld import (
    FrameActionAlignment,
    FrameAlignedActionInjection,
    build_frame_action_alignment,
)


class WanWorldFrameConditioned(WanWorldLite):
    """Unregistered base for frame Cross, frame AdaLN, and their hybrid."""

    FRAME_ADALN_ENABLED = False
    FRAME_CROSS_LAYERS: tuple[int, ...] = ()
    FRAME_FUTURE_GROUPS = 8
    # One action modulation projection is shared by all 30 Wan blocks. Each
    # depth still consumes its matching LiteAction hidden state and keeps the
    # pretrained Wan block's native modulation table.
    FRAME_MODULATION_BOTTLENECK = 256

    def _create_attention_injector(self):
        # Construct only the selected frame conditioning during the
        # parent initialization. This avoids allocating the global injector
        # while keeping the parent initialization log truthful.
        return FrameAlignedActionInjection(
            hidden_size=self.wan.hidden_size,
            num_heads=self.wan.num_heads,
            head_dim=self.wan.head_dim,
            action_tokens=self.ACTION_TOKENS,
            future_groups=self.FRAME_FUTURE_GROUPS,
            adaln_enabled=self.FRAME_ADALN_ENABLED,
            cross_layers=self.FRAME_CROSS_LAYERS,
            num_wan_layers=self.NUM_WAN_LAYERS,
            gamma_init=0.1,
            modulation_bottleneck=self.FRAME_MODULATION_BOTTLENECK,
        )

    def __init__(self, config=None, **kwargs) -> None:
        super().__init__(config=config, **kwargs)
        self.frame_injection = self.shared_attention
        # Keep checkpoints explicit: new policies live under frame_injection
        # and never masquerade as the historical global shared-attention path.
        del self.shared_attention

    def _video_velocity(
        self,
        x_t_video: torch.Tensor,
        t_video: torch.Tensor,
        text_embeddings,
        action_layers: tuple[torch.Tensor, ...],
        *,
        collect_attention_mass: bool = False,
        layer_callback: Optional[Callable[[int, torch.Tensor], None]] = None,
        layer_alignment_callback: Optional[Callable[[int, torch.Tensor, FrameActionAlignment], None]] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x_t_video.device.type == "cuda"):
            context = self.wan.prepare_text_emb(text_embeddings)
            x_wan, grid_sizes, seq_lens, token_metadata = self.wan.prepare_tokens(
                x_t_video,
                seq_len=self.wan_seq_len,
                multiview_mode=self.gen_multiview_mode,
                return_token_metadata=True,
            )
            if x_wan.size(1) != self.wan_seq_len or not torch.all(seq_lens == self.wan_seq_len):
                raise ValueError(
                    f"WanWorld frame-aligned layout requires exactly {self.wan_seq_len} valid video tokens per sample"
                )
            alignment = build_frame_action_alignment(
                token_metadata,
                video_seq_lens=seq_lens,
                action_tokens=self.ACTION_TOKENS,
            )
            if alignment.future_groups != self.FRAME_FUTURE_GROUPS:
                raise ValueError(
                    f"expected {self.FRAME_FUTURE_GROUPS} future latent groups, got {alignment.future_groups}"
                )

            e_full, e0 = self.wan.get_time_embedding(t_video, seq_len=self.wan_seq_len)
            freqs = self.wan.get_rope_freqs()
            diagnostics = {}

            for layer_idx in range(self.NUM_WAN_LAYERS):

                def run_wan_layer(
                    states: torch.Tensor,
                    current_action: torch.Tensor,
                    *,
                    current_layer_idx: int = layer_idx,
                ) -> torch.Tensor:
                    action_modulation = self.frame_injection.action_modulation(current_layer_idx, current_action)
                    video_q, video_k, video_v, e_chunks = self.wan.compute_self_attn_qkv(
                        current_layer_idx,
                        states,
                        e0,
                        grid_sizes,
                        freqs,
                        token_metadata=token_metadata,
                        action_modulation=action_modulation,
                        video_action_groups=(alignment.video_action_groups if action_modulation is not None else None),
                    )
                    video_output = self.wan.run_self_attention(
                        current_layer_idx,
                        video_q,
                        video_k,
                        video_v,
                        seq_lens,
                    )
                    collect_layer_diagnostics = (
                        collect_attention_mass and current_layer_idx in self.ATTENTION_MASS_LAYERS
                    )
                    video_output, cross_stats = self.frame_injection.add_frame_cross(
                        current_layer_idx,
                        video_q,
                        video_output,
                        current_action,
                        self.wan.net.blocks[current_layer_idx],
                        alignment,
                        collect_diagnostics=collect_layer_diagnostics,
                    )
                    if collect_layer_diagnostics:
                        for name, value in cross_stats.items():
                            diagnostics[f"frame_cross/layer_{current_layer_idx:02d}_{name}"] = value
                        if action_modulation is not None:
                            for name, value in self.frame_injection.modulation_statistics(
                                action_modulation.detach()
                            ).items():
                                diagnostics[f"frame_adaln/layer_{current_layer_idx:02d}_{name}"] = value

                    states = self.wan.compute_self_attn_output(current_layer_idx, states, video_output, e_chunks[2])
                    states = self.wan.compute_cross_attn(current_layer_idx, states, context, context_lens=None)
                    return self.wan.compute_ffn(current_layer_idx, states, e_chunks)

                if self.training and torch.is_grad_enabled() and not collect_attention_mass:
                    x_wan = checkpoint(
                        run_wan_layer,
                        x_wan,
                        action_layers[layer_idx],
                        use_reentrant=False,
                    )
                else:
                    x_wan = run_wan_layer(x_wan, action_layers[layer_idx])

                if layer_callback is not None:
                    layer_callback(layer_idx, x_wan)
                if layer_alignment_callback is not None:
                    layer_alignment_callback(layer_idx, x_wan, alignment)

            x_wan = self.wan.apply_final_layer(x_wan, e_full)
            velocity = torch.stack(
                self.wan.unpatchify(x_wan, grid_sizes, token_metadata=token_metadata),
                dim=0,
            ).float()
        return velocity, diagnostics
