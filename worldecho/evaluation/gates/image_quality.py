from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worldecho._video import read_video_rgb


@dataclass(frozen=True)
class ImageQualityResult:
    score: float
    raw_score: float
    threshold: float
    passed: bool
    frames: int
    model_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_image_quality_model(cfg: Any) -> Any:
    import torch
    from pyiqa.archs.musiq_arch import MUSIQ

    device = torch.device(cfg.device)
    model = MUSIQ(pretrained_model_path=cfg.model_path)
    model.to(device)
    model.eval()
    return model


def compute_image_quality(video_path: str | Path, cfg: Any, model: Any) -> ImageQualityResult:
    import torch
    import torchvision.transforms.functional as transform_functional

    frames, _ = read_video_rgb(video_path)
    device = torch.device(cfg.device)
    scores = []
    for frame in frames:
        image = torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        image = resize_short_edge_if_needed(
            image, max_short_edge=512, transform_functional=transform_functional
        )
        image = image.to(device)
        with torch.inference_mode():
            score = model(image)
        scores.append(float(score.detach().cpu().item()))

    raw_score = float(np.mean(scores))
    score = raw_score / 100.0
    return ImageQualityResult(
        score=score,
        raw_score=raw_score,
        threshold=float(cfg.threshold),
        passed=score >= float(cfg.threshold),
        frames=int(len(frames)),
        model_path=str(cfg.model_path),
    )


def resize_short_edge_if_needed(
    image: Any,
    *,
    max_short_edge: int,
    transform_functional: Any,
) -> Any:
    height = int(image.shape[2])
    width = int(image.shape[3])
    short_edge = min(height, width)
    if short_edge <= max_short_edge:
        return image

    scale = float(max_short_edge) / float(short_edge)
    return transform_functional.resize(
        image,
        [int(round(scale * height)), int(round(scale * width))],
        antialias=False,
    )
