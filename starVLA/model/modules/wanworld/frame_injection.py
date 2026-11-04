"""Frame-aligned action injection modules for WanWorldLite variants."""

from __future__ import annotations

import torch
import torch.nn as nn

from .frame_alignment import FrameActionAlignment


def _flash_attention(**kwargs):
    from wan.modules.attention import flash_attention

    return flash_attention(**kwargs)


class FrameActionModulation(nn.Module):
    """Shared low-rank per-future-latent AdaLN-Zero projection.

    The projection is reused at every Wan depth.  Layer specificity still
    comes from the corresponding action-transformer hidden state and Wan's
    native per-block modulation table; no block-local action MLP is added.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        action_tokens: int,
        future_groups: int,
        bottleneck_size: int = 256,
    ) -> None:
        super().__init__()
        if min(hidden_size, action_tokens, future_groups, bottleneck_size) <= 0:
            raise ValueError("frame action modulation dimensions must be positive")
        if action_tokens % future_groups != 0:
            raise ValueError("action_tokens must be divisible by future_groups")
        self.hidden_size = hidden_size
        self.action_tokens = action_tokens
        self.future_groups = future_groups
        self.actions_per_group = action_tokens // future_groups
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.down = nn.Linear(hidden_size, bottleneck_size, bias=True)
        self.up = nn.Linear(bottleneck_size, 6 * hidden_size, bias=True)
        nn.init.ones_(self.norm.weight)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, action_hidden: torch.Tensor) -> torch.Tensor:
        expected = (self.action_tokens, self.hidden_size)
        if action_hidden.ndim != 3 or tuple(action_hidden.shape[1:]) != expected:
            raise ValueError(
                f"FrameActionModulation expects [B, {expected[0]}, {expected[1]}], " f"got {tuple(action_hidden.shape)}"
            )
        grouped = action_hidden.unflatten(1, (self.future_groups, self.actions_per_group)).mean(dim=2)
        modulation = self.up(torch.nn.functional.silu(self.down(self.norm(grouped))))
        return modulation.unflatten(-1, (6, self.hidden_size))


def frame_cross_statistics(
    local_q: torch.Tensor,
    local_action_k: torch.Tensor,
    video_output: torch.Tensor,
    action_output: torch.Tensor,
    gamma: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Finite diagnostics for frame-local action attention."""

    scale = local_q.size(-1) ** -0.5
    scores = torch.einsum("bqhd,bkhd->bhqk", local_q.float(), local_action_k.float()) * scale
    probabilities = scores.softmax(dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    ratio = (
        gamma.float().abs()
        * action_output.float().flatten(-2).norm(dim=-1)
        / video_output.float().flatten(-2).norm(dim=-1).clamp_min(1e-8)
    ).flatten()
    return {
        "gamma_abs": gamma.float().abs(),
        "action_entropy_mean": entropy.mean(),
        "action_to_video_norm_mean": ratio.mean(),
        "action_to_video_norm_p50": torch.quantile(ratio, 0.50),
        "action_to_video_norm_p90": torch.quantile(ratio, 0.90),
    }


class FrameAlignedActionInjection(nn.Module):
    """Frame-level Cross/AdaLN conditioning used by WanWorld."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        action_tokens: int = 32,
        future_groups: int = 8,
        adaln_enabled: bool,
        cross_layers: tuple[int, ...],
        num_wan_layers: int = 30,
        gamma_init: float = 0.1,
        modulation_bottleneck: int = 256,
    ) -> None:
        super().__init__()
        if hidden_size != num_heads * head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")
        if len(set(cross_layers)) != len(cross_layers):
            raise ValueError("cross_layers must not contain duplicates")
        if any(layer < 0 or layer >= num_wan_layers for layer in cross_layers):
            raise ValueError("cross_layers contain an invalid Wan layer index")
        if gamma_init <= 0:
            raise ValueError("frame cross gamma_init must be positive")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.action_tokens = action_tokens
        self.future_groups = future_groups
        self.cross_layers = tuple(cross_layers)
        self.num_wan_layers = num_wan_layers
        self._cross_layer_to_gamma = {layer: index for index, layer in enumerate(self.cross_layers)}
        if self.cross_layers:
            self.gamma = nn.Parameter(torch.full((len(self.cross_layers),), float(gamma_init)))
        else:
            self.register_parameter("gamma", None)
        self.modulation_projection = (
            FrameActionModulation(
                hidden_size=hidden_size,
                action_tokens=action_tokens,
                future_groups=future_groups,
                bottleneck_size=modulation_bottleneck,
            )
            if adaln_enabled
            else None
        )
        self.diagnostic_prefix = "frame_injection"

    @property
    def adaln_enabled(self) -> bool:
        return self.modulation_projection is not None

    def action_modulation(
        self,
        layer_idx: int,
        action_hidden: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.modulation_projection is None:
            return None
        if layer_idx < 0 or layer_idx >= self.num_wan_layers:
            raise ValueError(f"invalid Wan layer index {layer_idx}")
        return self.modulation_projection(action_hidden)

    def uses_cross(self, layer_idx: int) -> bool:
        return layer_idx in self._cross_layer_to_gamma

    def _action_kv(
        self,
        action_hidden: torch.Tensor,
        wan_block: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if action_hidden.ndim != 3 or action_hidden.shape[1:] != (
            self.action_tokens,
            self.hidden_size,
        ):
            raise ValueError(
                "frame cross expects action hidden shape "
                f"[B, {self.action_tokens}, {self.hidden_size}], got "
                f"{tuple(action_hidden.shape)}"
            )
        normed = wan_block.norm1(action_hidden).float()
        attention = wan_block.self_attn
        batch_size = normed.size(0)
        k = attention.norm_k(attention.k(normed)).view(batch_size, self.action_tokens, self.num_heads, self.head_dim)
        v = attention.v(normed).view(batch_size, self.action_tokens, self.num_heads, self.head_dim)
        return k, v

    def add_frame_cross(
        self,
        layer_idx: int,
        video_q: torch.Tensor,
        video_output: torch.Tensor,
        action_hidden: torch.Tensor,
        wan_block: nn.Module,
        alignment: FrameActionAlignment,
        *,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self.uses_cross(layer_idx):
            return video_output, {}
        if alignment.future_groups != self.future_groups:
            raise ValueError(f"expected {self.future_groups} future groups, got {alignment.future_groups}")
        if alignment.actions_per_group * alignment.future_groups != self.action_tokens:
            raise ValueError("alignment action grouping does not match injector action tokens")

        batch_size, _, num_heads, head_dim = video_q.shape
        query_indices = alignment.group_query_indices
        if query_indices.shape[:2] != (batch_size, self.future_groups):
            raise ValueError("alignment group_query_indices batch/group dimensions do not match")
        queries_per_group = query_indices.size(2)
        gather_indices = query_indices[..., None, None].expand(-1, -1, -1, num_heads, head_dim)
        expanded_q = video_q[:, None].expand(-1, self.future_groups, -1, -1, -1)
        local_q = expanded_q.gather(2, gather_indices).reshape(
            batch_size * self.future_groups, queries_per_group, num_heads, head_dim
        )
        expanded_video_output = video_output[:, None].expand(-1, self.future_groups, -1, -1, -1)
        local_video_output = expanded_video_output.gather(2, gather_indices).reshape(
            batch_size * self.future_groups, queries_per_group, num_heads, head_dim
        )

        action_k, action_v = self._action_kv(action_hidden, wan_block)
        actions_per_group = alignment.actions_per_group
        local_action_k = action_k.unflatten(1, (self.future_groups, actions_per_group)).reshape(
            batch_size * self.future_groups, actions_per_group, num_heads, head_dim
        )
        local_action_v = action_v.unflatten(1, (self.future_groups, actions_per_group)).reshape(
            batch_size * self.future_groups, actions_per_group, num_heads, head_dim
        )
        local_action_output = _flash_attention(
            q=local_q,
            k=local_action_k,
            v=local_action_v,
            causal=False,
            window_size=(-1, -1),
        )
        assert self.gamma is not None
        gamma = self.gamma[self._cross_layer_to_gamma[layer_idx]].to(dtype=local_action_output.dtype)
        local_residual = (gamma * local_action_output).reshape(
            batch_size, self.future_groups, queries_per_group, num_heads, head_dim
        )
        action_residual = torch.zeros_like(video_output)
        flat_query_indices = query_indices.flatten(1, 2)[..., None, None].expand(-1, -1, num_heads, head_dim)
        action_residual.scatter_add_(
            1,
            flat_query_indices,
            local_residual.flatten(1, 2),
        )
        output = video_output + action_residual

        diagnostics = {}
        if collect_diagnostics:
            diagnostics = frame_cross_statistics(
                local_q.detach(),
                local_action_k.detach(),
                local_video_output.detach(),
                local_action_output.detach(),
                gamma.detach(),
            )
        return output, diagnostics

    def modulation_statistics(
        self,
        modulation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if modulation.ndim != 4 or modulation.size(2) != 6:
            raise ValueError("modulation statistics require [B, G, 6, D]")
        names = ("shift_attn", "scale_attn", "gate_attn", "shift_ffn", "scale_ffn", "gate_ffn")
        return {
            f"{name}_rms": modulation[:, :, index].float().square().mean().sqrt() for index, name in enumerate(names)
        }
