from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import numpy as np

ACTION_NORMALIZATION_CHECKPOINT_MINMAX_BINARY = "checkpoint_min_max_binary"


def normalize_worldsync_action_from_checkpoint(
    action: np.ndarray,
    norm_stats: Mapping[str, Any],
    *,
    action_dim: int,
    stats_key: str | None = None,
    binary_threshold: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the exact WorldSync training action transform.

    New checkpoints persist an explicit per-dimension ``normalization_modes``
    vector.  ``min_max`` dimensions use the checkpoint-global min/max transform
    without inference-only clipping, ``binary`` dimensions use ``x >
    binary_threshold``, and ``none`` dimensions pass through unchanged.  Older
    checkpoints lack that vector, so their historical ``mask=true`` min-max /
    ``mask=false`` binary contract remains supported as a compatibility fallback.
    """

    values = np.asarray(action, dtype=np.float32)
    if values.ndim != 2 or values.shape[-1] != int(action_dim):
        raise ValueError(
            f"expected WorldSync action [T,{int(action_dim)}], got {tuple(values.shape)}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("WorldSync raw action contains non-finite values")
    if not isinstance(norm_stats, Mapping) or not norm_stats:
        raise ValueError("WorldSync model.norm_stats must be a non-empty mapping")

    available_keys = sorted(str(key) for key in norm_stats)
    resolved_key = stats_key
    if resolved_key is None:
        if len(available_keys) != 1:
            raise ValueError(
                "WorldSync action_stats_key is required when checkpoint statistics contain "
                f"multiple keys: {available_keys}"
            )
        resolved_key = available_keys[0]
    if resolved_key not in norm_stats:
        raise KeyError(
            f"WorldSync action_stats_key={resolved_key!r} not found; available={available_keys}"
        )

    embodiment_stats = norm_stats[resolved_key]
    if not isinstance(embodiment_stats, Mapping) or "action" not in embodiment_stats:
        raise KeyError(f"WorldSync checkpoint statistics key {resolved_key!r} has no action block")
    action_stats = embodiment_stats["action"]
    if not isinstance(action_stats, Mapping):
        raise TypeError("WorldSync checkpoint action statistics must be a mapping")
    missing = [key for key in ("min", "max", "mask") if key not in action_stats]
    if missing:
        raise KeyError(f"WorldSync checkpoint action statistics missing {missing}")

    action_min = np.asarray(action_stats["min"], dtype=np.float32)
    action_max = np.asarray(action_stats["max"], dtype=np.float32)
    action_mask = np.asarray(action_stats["mask"], dtype=bool)
    expected_shape = (int(action_dim),)
    for name, array in (
        ("min", action_min),
        ("max", action_max),
        ("mask", action_mask),
    ):
        if array.shape != expected_shape:
            raise ValueError(
                f"WorldSync checkpoint action {name} shape must be {expected_shape}, got {array.shape}"
            )
    if not np.all(np.isfinite(action_min)) or not np.all(np.isfinite(action_max)):
        raise ValueError("WorldSync checkpoint action min/max contain non-finite values")
    if not np.isfinite(binary_threshold):
        raise ValueError(f"binary_threshold must be finite, got {binary_threshold}")

    saved_modes = action_stats.get("normalization_modes")
    if saved_modes is None:
        normalization_modes = np.where(action_mask, "min_max", "binary")
        modes_source = "legacy_mask_fallback"
    else:
        normalization_modes = np.asarray(saved_modes, dtype=object)
        if normalization_modes.shape != expected_shape:
            raise ValueError(
                "WorldSync checkpoint action normalization_modes shape must be "
                f"{expected_shape}, got {normalization_modes.shape}"
            )
        normalization_modes = np.asarray(
            [str(mode).lower() for mode in normalization_modes],
            dtype=object,
        )
        supported_modes = {"min_max", "binary", "none"}
        unsupported_modes = sorted(set(normalization_modes.tolist()) - supported_modes)
        if unsupported_modes:
            raise ValueError(
                "unsupported WorldSync checkpoint action normalization modes: "
                f"{unsupported_modes}; expected {sorted(supported_modes)}"
            )
        expected_mask = normalization_modes == "min_max"
        if not np.array_equal(action_mask, expected_mask):
            raise ValueError(
                "WorldSync checkpoint action mask disagrees with normalization_modes; "
                "mask must identify exactly the min_max dimensions"
            )
        modes_source = "checkpoint_normalization_modes"

    minmax_mask = normalization_modes == "min_max"
    binary_mask = normalization_modes == "binary"
    passthrough_mask = normalization_modes == "none"
    continuous_mask = minmax_mask | passthrough_mask
    if np.any(action_min[minmax_mask] > action_max[minmax_mask]):
        raise ValueError("WorldSync checkpoint action min exceeds max on a min_max dimension")

    normalized = values.copy()
    denominator = action_max - action_min
    nonconstant_minmax = minmax_mask & (denominator != 0)
    constant_minmax = minmax_mask & ~nonconstant_minmax
    normalized[..., nonconstant_minmax] = (
        2.0
        * (values[..., nonconstant_minmax] - action_min[nonconstant_minmax])
        / denominator[nonconstant_minmax]
        - 1.0
    )
    normalized[..., constant_minmax] = 0.0
    normalized[..., binary_mask] = (values[..., binary_mask] > float(binary_threshold)).astype(
        np.float32
    )
    normalized[..., passthrough_mask] = values[..., passthrough_mask]
    normalized = normalized.astype(np.float32, copy=False)

    metadata = {
        "action_normalization": ACTION_NORMALIZATION_CHECKPOINT_MINMAX_BINARY,
        "action_normalization_formula": ("min_max:2*(x-min)/(max-min)-1;none:x;binary:x>threshold"),
        "action_statistics_source": "model.norm_stats",
        "action_stats_key": resolved_key,
        "action_stats_min": action_min.tolist(),
        "action_stats_max": action_max.tolist(),
        "action_stats_mask": action_mask.tolist(),
        "action_stats_normalization_modes": normalization_modes.tolist(),
        "action_normalization_modes_source": modes_source,
        "action_continuous_dims": np.flatnonzero(continuous_mask).tolist(),
        "action_minmax_dims": np.flatnonzero(minmax_mask).tolist(),
        "action_passthrough_dims": np.flatnonzero(passthrough_mask).tolist(),
        "action_binary_dims": np.flatnonzero(binary_mask).tolist(),
        "action_constant_continuous_dims": np.flatnonzero(constant_minmax).tolist(),
        "binary_action_threshold": float(binary_threshold),
        "raw_action_min": float(values.min()),
        "raw_action_max": float(values.max()),
        "normalized_action_min": float(normalized.min()),
        "normalized_action_max": float(normalized.max()),
    }
    return normalized, metadata


def worldsync_video_to_rgb_frames(video: Any, *, output_view_index: int) -> np.ndarray:
    array = as_numpy(video)
    if array.ndim == 5:
        if array.shape[-1] == 3:
            # Native RGB video array: (B,T,H,W,C)
            frames = array[0]
        elif array.shape[1] == 3:
            # Raw WorldSync inference tensor: (B,3,T,H,W), usually float in [-1,1].
            frames = np.moveaxis(array[0], 0, -1)
        else:
            raise ValueError(f"cannot infer WorldSync video layout from shape={array.shape}")
    elif array.ndim == 6:
        if array.shape[-1] == 3:
            # Native RGB video array with views: (B,N,T,H,W,C)
            if output_view_index >= array.shape[1]:
                raise ValueError(
                    f"output_view_index={output_view_index} exceeds generated view count={array.shape[1]}"
                )
            frames = array[0, output_view_index]
        elif array.shape[2] == 3:
            # Raw WorldSync inference tensor: (B,N,3,T,H,W), usually float in [-1,1].
            if output_view_index >= array.shape[1]:
                raise ValueError(
                    f"output_view_index={output_view_index} exceeds generated view count={array.shape[1]}"
                )
            frames = np.moveaxis(array[0, output_view_index], 0, -1)
        else:
            raise ValueError(f"cannot infer WorldSync video layout from shape={array.shape}")
    else:
        raise ValueError(f"expected WorldSync video rank 5 or 6, got shape={array.shape}")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected RGB frames shape [T,H,W,3], got {frames.shape}")
    # Native floating-point WorldSync output is always in [-1, 1]. Its
    # observed pixels may all be positive, so infer no range from min/max.
    return video_array_to_uint8(frames, value_range="minus_one_one")


def video_array_to_uint8(frames: np.ndarray, *, value_range: str) -> np.ndarray:
    """Convert RGB pixels using the producer's declared floating-point range.

    [0, 1] is a subset of [-1, 1]; inspecting observed pixel values cannot
    distinguish the two encodings. Native WorldSync callers declare [-1, 1].
    uint8 pixels pass through unchanged.
    """
    frames = np.asarray(frames)
    if value_range not in {"minus_one_one", "zero_one", "zero_255"}:
        raise ValueError(f"unsupported video value_range: {value_range!r}")
    if frames.dtype == np.uint8:
        return frames
    if not np.issubdtype(frames.dtype, np.floating) or not np.isfinite(frames).all():
        raise ValueError("video pixels must be uint8 or finite floating-point values")
    frames_f = frames.astype(np.float32)
    if value_range == "minus_one_one":
        frames_f = (frames_f + 1.0) * 127.5
    elif value_range == "zero_one":
        frames_f = frames_f * 255.0
    return np.clip(np.rint(frames_f), 0, 255).astype(np.uint8)


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    # NumPy cannot represent torch.bfloat16. Widen exactly before converting
    # the native BF16 inference output; RGB range handling remains below.
    if str(getattr(value, "dtype", None)) == "torch.bfloat16":
        value = value.float()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        return numpy()
    return np.asarray(value)
