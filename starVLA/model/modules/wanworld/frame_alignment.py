"""Frame/action alignment for the fixed WanWorldBase multiview video layout."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FrameActionAlignment:
    """Map Wan video tokens to future action groups.

    ``video_action_groups`` uses ``-1`` for the current conditioning latent
    frame and ``0..G-1`` for future latent frames. ``group_query_indices``
    contains the exact video-token indices associated with every future group.
    """

    video_action_groups: torch.Tensor
    group_query_indices: torch.Tensor
    future_groups: int
    actions_per_group: int


def build_frame_action_alignment(
    token_metadata: dict[str, torch.Tensor] | None,
    *,
    video_seq_lens: torch.Tensor,
    action_tokens: int,
) -> FrameActionAlignment:
    """Build the natural ``4 actions -> 1 future latent slot`` routing.

    WanWorldBase concatenates view tokens, while each view is flattened in
    temporal-major ``[F, H, W]`` order. The mapping is derived from metadata
    rather than hard-coding the current 9x3x80 layout.
    """

    if token_metadata is None or "view_grid_sizes" not in token_metadata:
        raise ValueError("frame-aligned WanWorldBase requires multiview token metadata")
    view_grid_sizes = token_metadata["view_grid_sizes"]
    if view_grid_sizes.ndim != 3 or view_grid_sizes.size(-1) != 3:
        raise ValueError("view_grid_sizes must use [B, V, 3], got " f"{tuple(view_grid_sizes.shape)}")
    if video_seq_lens.ndim != 1 or video_seq_lens.size(0) != view_grid_sizes.size(0):
        raise ValueError("video_seq_lens must use [B] and match view_grid_sizes")
    if action_tokens <= 0:
        raise ValueError("action_tokens must be positive")

    batch_mappings = []
    batch_group_indices = []
    expected_future_groups = None
    expected_queries_per_group = None
    for sample_idx, sample_grids in enumerate(view_grid_sizes.tolist()):
        temporal_sizes = {int(grid[0]) for grid in sample_grids}
        if len(temporal_sizes) != 1:
            raise ValueError(
                "all views in a sample must share the same latent temporal length, " f"got {sorted(temporal_sizes)}"
            )
        temporal_slots = temporal_sizes.pop()
        future_groups = temporal_slots - 1
        if future_groups <= 0:
            raise ValueError(f"frame-aligned injection requires future latent slots, got {temporal_slots}")
        if action_tokens % future_groups != 0:
            raise ValueError(
                f"{action_tokens} action tokens cannot be evenly aligned to " f"{future_groups} future latent slots"
            )
        if expected_future_groups is None:
            expected_future_groups = future_groups
        elif future_groups != expected_future_groups:
            raise ValueError("all samples must share the same number of future latent slots")

        mapping_parts = []
        cursor = 0
        sample_indices = [[] for _ in range(future_groups)]
        for temporal, height, width in sample_grids:
            temporal = int(temporal)
            spatial_tokens = int(height) * int(width)
            if spatial_tokens <= 0:
                raise ValueError("view spatial token count must be positive")
            view_mapping = torch.arange(
                -1,
                temporal - 1,
                dtype=torch.long,
                device=view_grid_sizes.device,
            ).repeat_interleave(spatial_tokens)
            mapping_parts.append(view_mapping)
            for group_idx in range(future_groups):
                start = cursor + (group_idx + 1) * spatial_tokens
                sample_indices[group_idx].extend(range(start, start + spatial_tokens))
            cursor += temporal * spatial_tokens

        seq_len = int(video_seq_lens[sample_idx].item())
        if cursor != seq_len:
            raise ValueError(f"token metadata describes {cursor} tokens but video_seq_lens[{sample_idx}]={seq_len}")
        query_counts = {len(indices) for indices in sample_indices}
        if len(query_counts) != 1:
            raise ValueError("every future latent slot must have the same number of video queries")
        queries_per_group = query_counts.pop()
        if expected_queries_per_group is None:
            expected_queries_per_group = queries_per_group
        elif queries_per_group != expected_queries_per_group:
            raise ValueError("all samples must share the same number of queries per action group")

        batch_mappings.append(torch.cat(mapping_parts))
        batch_group_indices.append(torch.tensor(sample_indices, dtype=torch.long, device=view_grid_sizes.device))

    assert expected_future_groups is not None
    return FrameActionAlignment(
        video_action_groups=torch.stack(batch_mappings, dim=0),
        group_query_indices=torch.stack(batch_group_indices, dim=0),
        future_groups=expected_future_groups,
        actions_per_group=action_tokens // expected_future_groups,
    )
