from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worldecho._video import read_video_rgb


@dataclass(frozen=True)
class MotionSmoothnessResult:
    score: float | None
    threshold: float
    passed: bool
    skipped: bool
    reason: str | None
    frames: int
    candidate_pairs: int
    evaluated_pairs: int
    skipped_static_pairs: int
    mean_raw_diff: float | None
    model_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_vfimamba_model(cfg: Any) -> Any:
    import torch

    torch.backends.cudnn.enabled = False
    device = torch.device(cfg.device)
    if device.type != "cuda":
        raise ValueError("motion_smoothness requires a CUDA device")

    source_dir = resolve_vfimamba_source_dir(cfg.vfimamba_source_dir)
    add_vfimamba_source_dir(source_dir)
    ensure_vfimamba_module_name_available("config", source_dir / "config.py")

    import config as vfi_config
    from Trainer_finetune import Model, convert

    vfi_config.MODEL_CONFIG["LOGNAME"] = "VFIMamba"
    vfi_config.MODEL_CONFIG["MODEL_ARCH"] = vfi_config.init_model_config(
        F=32,
        depth=[2, 2, 2, 3, 3],
    )

    model = Model(-1)
    state = torch.load(cfg.model_path, map_location="cpu")
    model.net.load_state_dict(convert(state), strict=True)
    model.net.to(device)
    model.eval()
    return model


def compute_motion_smoothness(
    video_path: str | Path,
    cfg: Any,
    model: Any,
) -> MotionSmoothnessResult:
    import torch

    frames, _ = read_video_rgb(video_path)
    threshold = float(cfg.threshold)
    frame_count = int(len(frames))
    if frame_count < 3:
        return _skipped_result(
            cfg=cfg,
            reason="insufficient_frames",
            frames=frame_count,
            candidate_pairs=0,
            evaluated_pairs=0,
            skipped_static_pairs=0,
            mean_raw_diff=None,
        )

    device = torch.device(cfg.device)
    if device.type != "cuda":
        raise ValueError("motion_smoothness requires a CUDA device")

    even_frames = frames[::2]
    odd_frames = frames[1::2]
    candidate_pairs = min(max(len(even_frames) - 1, 0), len(odd_frames))
    if candidate_pairs == 0:
        return _skipped_result(
            cfg=cfg,
            reason="insufficient_frame_pairs",
            frames=frame_count,
            candidate_pairs=0,
            evaluated_pairs=0,
            skipped_static_pairs=0,
            mean_raw_diff=None,
        )

    input_padder_cls = None
    ssim_fn = None
    scores: list[float] = []
    raw_diffs: list[float] = []
    skipped_static_pairs = 0
    static_diff_threshold = float(cfg.static_diff_threshold)

    for pair_index in range(candidate_pairs):
        first_frame = even_frames[pair_index]
        last_frame = even_frames[pair_index + 1]
        mid_frame = odd_frames[pair_index]
        raw_diff = float(
            np.mean(np.abs(first_frame.astype(np.float32) - last_frame.astype(np.float32)))
        )
        raw_diffs.append(raw_diff)
        if raw_diff < static_diff_threshold:
            skipped_static_pairs += 1
            continue

        if input_padder_cls is None or ssim_fn is None:
            input_padder_cls, ssim_fn = load_vfimamba_runtime_helpers(cfg.vfimamba_source_dir)
        first_tensor = frame_to_tensor(first_frame, device, torch)
        last_tensor = frame_to_tensor(last_frame, device, torch)
        mid_tensor = frame_to_tensor(mid_frame, device, torch)
        padder = input_padder_cls(first_tensor.shape, divisor=32)
        first_tensor, last_tensor = padder.pad(first_tensor, last_tensor)
        with torch.inference_mode():
            pred_tensor = model.inference(
                first_tensor,
                last_tensor,
                True,
                TTA=True,
                fast_TTA=True,
                scale=0.0,
            )
        pred_tensor = padder.unpad(pred_tensor).clamp(0.0, 1.0)
        ssim_value = float(ssim_fn(pred_tensor, mid_tensor).detach().cpu().item())
        scores.append(ssim_value * float(np.log1p(raw_diff)))

    mean_raw_diff = float(np.mean(raw_diffs)) if raw_diffs else None
    if not scores:
        return _skipped_result(
            cfg=cfg,
            reason="no_dynamic_frame_pairs",
            frames=frame_count,
            candidate_pairs=int(candidate_pairs),
            evaluated_pairs=0,
            skipped_static_pairs=int(skipped_static_pairs),
            mean_raw_diff=mean_raw_diff,
        )

    score = float(np.mean(scores))
    return MotionSmoothnessResult(
        score=score,
        threshold=threshold,
        passed=score >= threshold,
        skipped=False,
        reason=None,
        frames=frame_count,
        candidate_pairs=int(candidate_pairs),
        evaluated_pairs=int(len(scores)),
        skipped_static_pairs=int(skipped_static_pairs),
        mean_raw_diff=mean_raw_diff,
        model_path=str(cfg.model_path),
    )


def resolve_vfimamba_source_dir(source_dir: str | Path) -> Path:
    path = Path(source_dir)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def add_vfimamba_source_dir(source_dir: Path) -> None:
    source_path = str(source_dir)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)


def ensure_vfimamba_module_name_available(module_name: str, expected_file: Path) -> None:
    loaded_module = sys.modules.get(module_name)
    if loaded_module is None:
        return
    loaded_file = Path(loaded_module.__file__).resolve()
    if loaded_file != expected_file.resolve():
        raise RuntimeError(
            f"Module name {module_name!r} is already loaded from {loaded_file}, "
            f"expected {expected_file.resolve()}"
        )


def load_vfimamba_runtime_helpers(source_dir: str | Path) -> tuple[Any, Any]:
    resolved_source_dir = resolve_vfimamba_source_dir(source_dir)
    add_vfimamba_source_dir(resolved_source_dir)

    from benchmark.utils.padder import InputPadder
    from benchmark.utils.pytorch_msssim import ssim_matlab

    return InputPadder, ssim_matlab


def frame_to_tensor(frame: np.ndarray, device: Any, torch_module: Any) -> Any:
    return (
        torch_module.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device)
        / 255.0
    )


def _skipped_result(
    *,
    cfg: Any,
    reason: str,
    frames: int,
    candidate_pairs: int,
    evaluated_pairs: int,
    skipped_static_pairs: int,
    mean_raw_diff: float | None,
) -> MotionSmoothnessResult:
    return MotionSmoothnessResult(
        score=None,
        threshold=float(cfg.threshold),
        passed=True,
        skipped=True,
        reason=reason,
        frames=int(frames),
        candidate_pairs=int(candidate_pairs),
        evaluated_pairs=int(evaluated_pairs),
        skipped_static_pairs=int(skipped_static_pairs),
        mean_raw_diff=mean_raw_diff,
        model_path=str(cfg.model_path),
    )
