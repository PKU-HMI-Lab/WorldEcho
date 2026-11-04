"""Wan-aligned lightweight numerical-action Transformer for WanWorldBase.

The residual stream is always 3072-wide so every layer can enter the
corresponding Wan block without a learned channel adapter.  Computation inside
each block is deliberately bottlenecked: eight query heads and four KV heads
use 128-dimensional heads, while the SwiGLU intermediate width is only 1024.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    paired = x.unflatten(-1, (-1, 2))
    rotated = torch.stack((-paired[..., 1], paired[..., 0]), dim=-1)
    return rotated.flatten(-2)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.view(1, 1, cos.size(0), cos.size(1))
    sin = sin.view(1, 1, sin.size(0), sin.size(1))
    return x * cos + _rotate_half(x) * sin


class LiteActionAttention(nn.Module):
    """Bidirectional 1-D RoPE GQA with a 3072-wide input/output stream."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        residual_scale: float,
    ) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("LiteAction num_q_heads must be divisible by num_kv_heads")
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)

        for projection in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.xavier_uniform_(projection.weight)
        with torch.no_grad():
            self.o_proj.weight.mul_(residual_scale)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len = hidden_states.shape[:2]
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_q_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scaling,
            enable_gqa=self.num_q_heads != self.num_kv_heads,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.o_proj(attended)


class LiteActionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, residual_scale: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        for projection in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.xavier_uniform_(projection.weight)
        with torch.no_grad():
            self.down_proj.weight.mul_(residual_scale)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class LiteActionBlock(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        residual_scale: float,
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.self_attn = LiteActionAttention(
            hidden_size=hidden_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            residual_scale=residual_scale,
        )
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.mlp = LiteActionMLP(hidden_size, intermediate_size, residual_scale)
        nn.init.ones_(self.input_layernorm.weight)
        nn.init.ones_(self.post_attention_layernorm.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), cos, sin)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class LiteActionEncoder(nn.Module):
    """Thirty-layer random Action Transformer aligned one-to-one with Wan."""

    ACTION_DIM = 20
    ACTION_TOKENS = 32
    HIDDEN_SIZE = 3072
    NUM_LAYERS = 30
    NUM_Q_HEADS = 8
    NUM_KV_HEADS = 4
    HEAD_DIM = 128
    INTERMEDIATE_SIZE = 1024
    ROPE_THETA = 10_000.0

    def __init__(
        self,
        *,
        action_dim: int = ACTION_DIM,
        action_tokens: int = ACTION_TOKENS,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        num_q_heads: int = NUM_Q_HEADS,
        num_kv_heads: int = NUM_KV_HEADS,
        head_dim: int = HEAD_DIM,
        intermediate_size: int = INTERMEDIATE_SIZE,
        rope_theta: float = ROPE_THETA,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("LiteAction head_dim must be even for rotary embeddings")
        if min(action_dim, action_tokens, hidden_size, num_layers, intermediate_size) <= 0:
            raise ValueError("LiteAction dimensions and layer count must be positive")

        self.action_dim = action_dim
        self.action_tokens = action_tokens
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size

        self.action_in = nn.Linear(action_dim, hidden_size, bias=True)
        nn.init.xavier_uniform_(self.action_in.weight)
        nn.init.zeros_(self.action_in.bias)
        residual_scale = 1.0 / math.sqrt(2.0 * num_layers)
        self.layers = nn.ModuleList(
            [
                LiteActionBlock(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    residual_scale=residual_scale,
                )
                for _ in range(num_layers)
            ]
        )
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _position_embeddings(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(self.action_tokens, device=hidden_states.device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.to(device=hidden_states.device))
        embeddings = frequencies.repeat_interleave(2, dim=-1)
        return embeddings.cos().to(hidden_states.dtype), embeddings.sin().to(hidden_states.dtype)

    def forward(self, actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        expected = (self.action_tokens, self.action_dim)
        if actions.ndim != 3 or tuple(actions.shape[1:]) != expected:
            raise ValueError(
                f"LiteActionEncoder expects clean actions shaped [B, {expected[0]}, {expected[1]}], "
                f"got {tuple(actions.shape)}"
            )
        hidden_states = self.action_in(actions)
        cos, sin = self._position_embeddings(hidden_states)
        layer_outputs = []
        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                hidden_states = checkpoint(
                    layer,
                    hidden_states,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, cos, sin)
            layer_outputs.append(hidden_states)
        return tuple(layer_outputs)
