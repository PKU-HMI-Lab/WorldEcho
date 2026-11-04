"""Training-only Action-Forcing Expert for WanWorld.

The expert is a read-only side branch: its query tokens read the hidden video
tokens after every Wan block, but its outputs are never written back into the
video stream.  Gradients are intentionally allowed to reach the Wan context so
that the video backbone must preserve action-consequential state information.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class ActionForcingTimestepEmbedder(nn.Module):
    """Preserve the source expert's learned zero-timestep query embedding."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size * 4),
            nn.SiLU(),
            nn.Linear(self.hidden_size * 4, self.hidden_size),
        )

    @staticmethod
    def sinusoidal_embedding(
        timesteps: torch.Tensor,
        dim: int,
        max_period: int = 10_000,
    ) -> torch.Tensor:
        half = dim // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(
                half,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / max(half, 1)
        )
        arguments = timesteps.float()[:, None] * frequencies[None]
        embedding = torch.cat(
            [torch.cos(arguments), torch.sin(arguments)],
            dim=-1,
        )
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])],
                dim=-1,
            )
        return embedding

    def forward(
        self,
        timesteps: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        embedding = self.sinusoidal_embedding(timesteps, self.hidden_size)
        return self.mlp(embedding).to(dtype=dtype)


class ActionForcingExpertBlock(nn.Module):
    """Future-state token self-attention, video cross-attention, then FFN."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm_self = nn.LayerNorm(hidden_size)
        self.self_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_cross = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        video_context: torch.Tensor,
        context_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed = self.norm_self(hidden_states)
        hidden_states = (
            hidden_states
            + self.self_attn(
                normed,
                normed,
                normed,
                need_weights=False,
            )[0]
        )

        normed = self.norm_cross(hidden_states)
        hidden_states = (
            hidden_states
            + self.cross_attn(
                normed,
                video_context,
                video_context,
                key_padding_mask=context_padding_mask,
                attn_mask=attn_bias,
                need_weights=False,
            )[0]
        )
        return hidden_states + self.ff(self.norm_ff(hidden_states))


class ActionForcingExpert(nn.Module):
    """Decode 32 clean future states from depth-matched Wan hidden states."""

    def __init__(
        self,
        *,
        state_dim: int,
        video_hidden_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        future_steps: int,
        learnable_query: bool = False,
        learnable_query_shared: bool = False,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"AFE hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        if min(state_dim, video_hidden_size, hidden_size, num_layers, future_steps) <= 0:
            raise ValueError("AFE dimensions and layer counts must be positive")
        self.state_dim = int(state_dim)
        self.future_steps = int(future_steps)
        self.query_projection = nn.Linear(self.state_dim, hidden_size)
        self.position_embedding = nn.Parameter(torch.zeros(1, self.future_steps, hidden_size))
        self.learnable_query = bool(learnable_query)
        self.learnable_query_shared = bool(learnable_query_shared)
        if self.learnable_query_shared and not self.learnable_query:
            raise ValueError("shared AFE query requires learnable_query=True")
        if self.learnable_query:
            query_steps = 1 if self.learnable_query_shared else self.future_steps
            self.learnable_state_query = nn.Parameter(torch.empty(1, query_steps, self.state_dim))
            nn.init.normal_(self.learnable_state_query, std=0.02)
        self.timestep_embedding = ActionForcingTimestepEmbedder(hidden_size)
        self.context_norm = nn.LayerNorm(video_hidden_size)
        self.context_projection = nn.Linear(video_hidden_size, hidden_size)
        self.blocks = nn.ModuleList([ActionForcingExpertBlock(hidden_size, num_heads) for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(hidden_size)
        self.output_projection = nn.Linear(hidden_size, self.state_dim)

    def init_query_tokens(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.learnable_query:
            base_state = self.learnable_state_query.to(
                device=device,
                dtype=dtype,
            ).expand(batch_size, self.future_steps, -1)
        else:
            base_state = torch.zeros(
                batch_size,
                self.future_steps,
                self.state_dim,
                device=device,
                dtype=dtype,
            )
        hidden_states = self.query_projection(base_state)
        if timesteps is None:
            timesteps = torch.zeros(batch_size, device=device, dtype=torch.float32)
        else:
            timesteps = torch.as_tensor(
                timesteps,
                device=device,
                dtype=torch.float32,
            )
            if timesteps.ndim == 0:
                timesteps = timesteps.expand(batch_size)
            if tuple(timesteps.shape) != (batch_size,):
                raise ValueError(f"AFE timesteps must use shape {(batch_size,)}, got " f"{tuple(timesteps.shape)}")
        hidden_states = hidden_states + self.position_embedding.to(
            device=device,
            dtype=hidden_states.dtype,
        )
        return (
            hidden_states
            + self.timestep_embedding(
                timesteps,
                dtype=hidden_states.dtype,
            )[:, None]
        )

    def run_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        video_context: torch.Tensor,
        context_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer_idx < 0 or layer_idx >= len(self.blocks):
            raise ValueError(f"AFE layer_idx={layer_idx} outside [0, {len(self.blocks) - 1}]")
        projected_context = self.context_projection(self.context_norm(video_context)).to(dtype=hidden_states.dtype)
        return self.blocks[layer_idx](
            hidden_states,
            projected_context,
            context_padding_mask=context_padding_mask,
            attn_bias=attn_bias,
        )

    def predict(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.output_norm(hidden_states))


def build_slot_read_context(
    video_hidden: torch.Tensor,
    group_query_indices: torch.Tensor,
    *,
    future_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather future-slot tokens and mask each state query to its aligned slot."""
    if video_hidden.ndim != 3:
        raise ValueError("slot read video_hidden must use [B,L,D], got " f"{tuple(video_hidden.shape)}")
    if group_query_indices.ndim != 3:
        raise ValueError("slot read group_query_indices must use [B,G,Q], got " f"{tuple(group_query_indices.shape)}")
    if group_query_indices.shape[0] != video_hidden.shape[0]:
        raise ValueError("slot read batch mismatch")
    if group_query_indices.numel() == 0:
        raise ValueError("slot read requires non-empty slot indices")
    if int(group_query_indices.min()) < 0 or int(group_query_indices.max()) >= int(video_hidden.shape[1]):
        raise ValueError("slot read group_query_indices are out of range")
    groups = int(group_query_indices.shape[1])
    if groups <= 0 or future_steps % groups != 0:
        raise ValueError(f"future_steps={future_steps} must be divisible by slot groups={groups}")
    steps_per_group = future_steps // groups

    batch_indices = torch.arange(video_hidden.shape[0], device=video_hidden.device)[:, None, None]
    slot_tokens = video_hidden[batch_indices, group_query_indices]
    batch_size, _, tokens_per_group, hidden_dim = slot_tokens.shape
    context = slot_tokens.reshape(batch_size, groups * tokens_per_group, hidden_dim)

    attn_bias = video_hidden.new_full((future_steps, groups * tokens_per_group), float("-inf"))
    for group_idx in range(groups):
        attn_bias[
            group_idx * steps_per_group : (group_idx + 1) * steps_per_group,
            group_idx * tokens_per_group : (group_idx + 1) * tokens_per_group,
        ] = 0.0
    return context, attn_bias
