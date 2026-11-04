from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worldecho._video import probe_video, read_video_rgb

LEGACY_TEXT_SAM3_METHOD = "legacy_text_sam3"
MASK_TRACK_T8_N16_METHOD = "mask_track_t8_n16"
ARM_NAMES = {1: "left", 2: "right"}


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    center: tuple[float, float]
    prompt: str


@dataclass(frozen=True)
class EEFVisibilityResult:
    passed: bool
    detectability: float
    threshold: float
    frames: int
    detected_frames: int
    prompts: tuple[str, ...]
    resize_width: int
    resize_height: int
    model_dir: str
    checkpoint_path: str
    bpe_path: str
    source_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MaskTrackEEFVisibilityResult:
    passed: bool
    method: str
    detectability: float
    threshold: float
    frames: int
    detected_frames: int
    presence_logit_threshold: float
    minimum_qualifying_frames: int
    comparison: str
    promptable_arms: tuple[str, ...]
    left_prompt_available: bool
    right_prompt_available: bool
    left_detected_frames: int
    right_detected_frames: int
    both_detected_frames: int
    left_presence_logits: tuple[float | None, ...]
    right_presence_logits: tuple[float | None, ...]
    left_mask_pixels: int
    right_mask_pixels: int
    mask_cache_dir: str
    mask_metadata_path: str
    checkpoint_path: str
    bpe_path: str
    source_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Sam3EndEffectorDetector:
    def __init__(self, cfg: Any) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.cfg = cfg
        self.torch = torch
        device = torch.device(cfg.sam3_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for SAM3 eef_visibility")

        model = build_sam3_image_model(
            checkpoint_path=str(cfg.sam3_checkpoint_path),
            bpe_path=str(cfg.sam3_bpe_path),
            device="cuda" if device.type == "cuda" else str(device),
            eval_mode=True,
            load_from_HF=False,
        )
        model.to(device)
        self.processor = Sam3Processor(
            model,
            device=str(device),
            confidence_threshold=float(cfg.sam3_confidence_threshold),
        )

    def detect_frame(self, frame_rgb: np.ndarray) -> list[Detection]:
        from PIL import Image

        image = Image.fromarray(frame_rgb)
        state = self.processor.set_image(image)
        detections: list[Detection] = []
        for prompt in self.cfg.sam3_prompts:
            state = self.processor.set_text_prompt(state=state, prompt=prompt)
            detections.extend(
                detections_from_sam3_state(
                    state,
                    prompt=str(prompt),
                    confidence_threshold=float(self.cfg.sam3_confidence_threshold),
                    torch_module=self.torch,
                )
            )

        return nms_detections(detections, float(self.cfg.sam3_nms_iou_threshold))


class Sam3FirstFrameMaskTracker:
    def __init__(self, cfg: Any) -> None:
        import torch
        from sam3.model_builder import build_sam3_video_model

        device = torch.device(cfg.sam3_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for SAM3 mask-track eef_visibility")

        model = build_sam3_video_model(
            checkpoint_path=str(cfg.sam3_checkpoint_path),
            bpe_path=str(cfg.sam3_bpe_path),
            load_from_HF=False,
            device=str(device),
            apply_temporal_disambiguation=True,
        ).eval()
        model.tracker.backbone = model.detector.backbone
        self.model = model
        self.tracker = model.tracker
        self.torch = torch

    def track(
        self,
        video_path: str | Path,
        bound_masks: dict[int, np.ndarray],
        max_frame_num_to_track: int,
    ) -> list[dict[int, tuple[float, int]]]:
        if max_frame_num_to_track <= 0:
            raise ValueError(
                "max_frame_num_to_track must be positive, got "
                f"{max_frame_num_to_track} for {video_path}"
            )
        inference_state = initialize_tracking_video(self.tracker, video_path)
        for obj_id, mask in sorted(bound_masks.items()):
            self.tracker.add_new_mask(
                inference_state,
                frame_idx=0,
                obj_id=obj_id,
                mask=self.torch.from_numpy(mask),
            )

        records: dict[int, dict[int, tuple[float, int]]] = {}
        for frame_idx, obj_ids, _, video_res_masks, obj_scores in self.tracker.propagate_in_video(
            inference_state,
            start_frame_idx=0,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=False,
            propagate_preflight=True,
            tqdm_disable=True,
        ):
            frame_record: dict[int, tuple[float, int]] = {}
            for index, raw_obj_id in enumerate(obj_ids):
                obj_id = int(raw_obj_id)
                score = scalar_logit(obj_scores[index])
                mask_pixels = int((video_res_masks[index, 0] > 0.0).sum().item())
                frame_record[obj_id] = (score, mask_pixels)
            records[int(frame_idx)] = frame_record

        if not records:
            raise RuntimeError(f"SAM3 mask tracking returned no frames for {video_path}")
        expected_indices = list(range(len(records)))
        if sorted(records) != expected_indices:
            raise RuntimeError(
                f"SAM3 mask tracking returned non-contiguous frames for {video_path}: "
                f"{sorted(records)}"
            )
        return [records[index] for index in expected_indices]


def initialize_tracking_video(tracker: Any, video_path: str | Path) -> dict:
    """Use SAM3's unchanged file decoder for containers outside its MP4 suffix gate."""
    if Path(video_path).suffix.lower() == ".mp4":
        return tracker.init_state(video_path=str(video_path))
    from sam3.model.utils.sam2_utils import load_video_frames_from_video_file

    images, height, width = load_video_frames_from_video_file(
        video_path=str(video_path),
        image_size=tracker.image_size,
        offload_video_to_cpu=False,
        compute_device=tracker.device,
    )
    state = tracker.init_state(video_height=height, video_width=width, num_frames=len(images))
    state["images"] = images
    return state


def load_sam3_detector(cfg: Any) -> Sam3EndEffectorDetector:
    resolve_sam3_paths(cfg)
    source_dir = resolve_sam3_source_dir(cfg.sam3_source_dir)
    add_sam3_source_dir(source_dir)
    ensure_sam3_module_name_available(source_dir)
    return Sam3EndEffectorDetector(cfg)


def load_sam3_mask_tracker(cfg: Any) -> Sam3FirstFrameMaskTracker:
    resolve_sam3_paths(cfg)
    source_dir = resolve_sam3_source_dir(cfg.sam3_source_dir)
    add_sam3_source_dir(source_dir)
    ensure_sam3_module_name_available(source_dir)
    return Sam3FirstFrameMaskTracker(cfg)


def compute_eef_visibility(
    video_path: str | Path,
    cfg: Any,
    detector: Any,
) -> EEFVisibilityResult:
    frames, _ = read_video_rgb(video_path)
    resized_frames = resize_frames_with_ffmpeg(
        frames,
        width=int(cfg.sam3_resize_width),
        height=int(cfg.sam3_resize_height),
    )

    detected_frames = 0
    for frame in resized_frames:
        detections = detector.detect_frame(frame)
        if detections:
            detected_frames += 1

    detectability = float(detected_frames) / float(len(resized_frames))
    threshold = float(cfg.threshold)
    return EEFVisibilityResult(
        passed=detectability >= threshold,
        detectability=detectability,
        threshold=threshold,
        frames=int(len(resized_frames)),
        detected_frames=int(detected_frames),
        prompts=tuple(str(prompt) for prompt in cfg.sam3_prompts),
        resize_width=int(cfg.sam3_resize_width),
        resize_height=int(cfg.sam3_resize_height),
        model_dir=str(cfg.sam3_model_dir),
        checkpoint_path=str(cfg.sam3_checkpoint_path),
        bpe_path=str(cfg.sam3_bpe_path),
        source_dir=str(cfg.sam3_source_dir),
    )


def compute_mask_track_eef_visibility(
    video_path: str | Path,
    chunk_id: str,
    cfg: Any,
    tracker: Sam3FirstFrameMaskTracker,
) -> MaskTrackEEFVisibilityResult:
    video_info = probe_video(video_path)
    if video_info.frames <= 0:
        raise RuntimeError(f"Cannot determine native frame count for {video_path}")
    mask_cache_dir = Path(cfg.mask_cache_dir)
    bound_masks, mask_metadata = load_bound_eef_masks(
        mask_cache_dir,
        chunk_id,
        width=video_info.width,
        height=video_info.height,
    )
    frame_records = tracker.track(video_path, bound_masks, video_info.frames)
    if len(frame_records) != video_info.frames:
        raise RuntimeError(
            f"SAM3 mask tracking returned {len(frame_records)}/{video_info.frames} frames "
            f"for {video_path}"
        )

    presence_threshold = float(cfg.presence_logit_threshold)
    minimum_frames = int(cfg.minimum_qualifying_frames)
    if minimum_frames <= 0:
        raise ValueError(f"minimum_qualifying_frames must be positive, got {minimum_frames}")

    active_obj_ids = tuple(sorted(bound_masks))
    detected_by_arm: dict[int, list[bool]] = {1: [], 2: []}
    logits_by_arm: dict[int, list[float | None]] = {1: [], 2: []}
    qualifying_frames = 0
    both_detected_frames = 0
    for frame_record in frame_records:
        frame_detected: dict[int, bool] = {}
        for obj_id in (1, 2):
            item = frame_record.get(obj_id)
            logit = None if item is None else float(item[0])
            mask_pixels = 0 if item is None else int(item[1])
            detected = bool(
                obj_id in bound_masks
                and logit is not None
                and logit >= presence_threshold
                and mask_pixels > 0
            )
            logits_by_arm[obj_id].append(logit)
            detected_by_arm[obj_id].append(detected)
            frame_detected[obj_id] = detected
        if all(frame_detected[obj_id] for obj_id in active_obj_ids):
            qualifying_frames += 1
        if frame_detected[1] and frame_detected[2]:
            both_detected_frames += 1

    frames = len(frame_records)
    detectability = float(qualifying_frames) / float(frames)
    threshold = float(minimum_frames) / float(frames)
    metadata_path = mask_cache_dir / chunk_id / "metadata.json"
    return MaskTrackEEFVisibilityResult(
        passed=qualifying_frames >= minimum_frames,
        method=MASK_TRACK_T8_N16_METHOD,
        detectability=detectability,
        threshold=threshold,
        frames=frames,
        detected_frames=qualifying_frames,
        presence_logit_threshold=presence_threshold,
        minimum_qualifying_frames=minimum_frames,
        comparison="inclusive_greater_equal",
        promptable_arms=tuple(ARM_NAMES[obj_id] for obj_id in active_obj_ids),
        left_prompt_available=1 in active_obj_ids,
        right_prompt_available=2 in active_obj_ids,
        left_detected_frames=sum(detected_by_arm[1]),
        right_detected_frames=sum(detected_by_arm[2]),
        both_detected_frames=both_detected_frames,
        left_presence_logits=tuple(logits_by_arm[1]),
        right_presence_logits=tuple(logits_by_arm[2]),
        left_mask_pixels=int(mask_metadata["left_pixels"]),
        right_mask_pixels=int(mask_metadata["right_pixels"]),
        mask_cache_dir=str(mask_cache_dir),
        mask_metadata_path=str(metadata_path),
        checkpoint_path=str(cfg.sam3_checkpoint_path),
        bpe_path=str(cfg.sam3_bpe_path),
        source_dir=str(cfg.sam3_source_dir),
    )


TEXT_DETECT_UNION_METHOD = "text_detect_union"
UNION_MIN_QUALIFYING_NUMERATOR = 16
UNION_MIN_QUALIFYING_DENOMINATOR = 33


@dataclass(frozen=True)
class TextDetectUnionEEFVisibilityResult:
    passed: bool
    method: str
    detectability: float
    frames: int
    sampled_frames: int
    detected_frames: int
    min_qualifying_frames: int
    detect_stride: int
    rescued_by_text_detect: bool
    mask_track_passed: bool
    mask_track_detectability: float
    mask_track: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def union_min_qualifying_frames(sampled_frames: int) -> int:
    if sampled_frames <= 0:
        raise ValueError(f"sampled_frames must be positive, got {sampled_frames}")
    return -(-UNION_MIN_QUALIFYING_NUMERATOR * sampled_frames // UNION_MIN_QUALIFYING_DENOMINATOR)


def text_detect_union_verdict(
    mask_track_passed: bool,
    detected_frames: int,
    sampled_frames: int,
) -> bool:
    if mask_track_passed:
        return True
    return detected_frames >= union_min_qualifying_frames(sampled_frames)


def compute_text_detect_union_eef_visibility(
    video_path: str | Path,
    chunk_id: str,
    cfg: Any,
    detector: Any,
    tracker: Any,
) -> TextDetectUnionEEFVisibilityResult:
    detect_stride = int(getattr(cfg, "union_detect_stride", 1))
    if detect_stride <= 0:
        raise ValueError(f"union_detect_stride must be positive, got {detect_stride}")
    mask_result = compute_mask_track_eef_visibility(video_path, chunk_id, cfg, tracker)
    if mask_result.passed:
        return TextDetectUnionEEFVisibilityResult(
            passed=True,
            method=TEXT_DETECT_UNION_METHOD,
            detectability=mask_result.detectability,
            frames=mask_result.frames,
            sampled_frames=0,
            detected_frames=0,
            min_qualifying_frames=0,
            detect_stride=detect_stride,
            rescued_by_text_detect=False,
            mask_track_passed=True,
            mask_track_detectability=mask_result.detectability,
            mask_track=mask_result.to_dict(),
        )
    frames, _ = read_video_rgb(video_path)
    resized_frames = resize_frames_with_ffmpeg(
        frames,
        width=int(cfg.sam3_resize_width),
        height=int(cfg.sam3_resize_height),
    )
    sampled = resized_frames[::detect_stride]
    sampled_frames = len(sampled)
    detected_frames = 0
    for frame in sampled:
        if detector.detect_frame(frame):
            detected_frames += 1
    min_frames = union_min_qualifying_frames(sampled_frames)
    passed = detected_frames >= min_frames
    return TextDetectUnionEEFVisibilityResult(
        passed=passed,
        method=TEXT_DETECT_UNION_METHOD,
        detectability=detected_frames / sampled_frames,
        frames=mask_result.frames,
        sampled_frames=sampled_frames,
        detected_frames=detected_frames,
        min_qualifying_frames=min_frames,
        detect_stride=detect_stride,
        rescued_by_text_detect=passed,
        mask_track_passed=False,
        mask_track_detectability=mask_result.detectability,
        mask_track=mask_result.to_dict(),
    )


def load_bound_eef_masks(
    mask_cache_dir: str | Path,
    chunk_id: str,
    *,
    width: int,
    height: int,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    import json
    from PIL import Image

    chunk_dir = Path(mask_cache_dir) / chunk_id
    metadata_path = chunk_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["chunk_id"] != chunk_id:
        raise ValueError(
            f"Mask-cache chunk mismatch at {metadata_path}: "
            f"{metadata['chunk_id']} != {chunk_id}"
        )

    masks: dict[int, np.ndarray] = {}
    for obj_id, arm in ARM_NAMES.items():
        mask_path = chunk_dir / f"{arm}_mask.png"
        with Image.open(mask_path) as image:
            source_size = image.size
            grayscale = image.convert("L")
            source_mask = np.asarray(grayscale) > 127
            resized_mask = (
                np.asarray(grayscale.resize((width, height), resample=Image.Resampling.NEAREST))
                > 127
            )
        expected_pixels = int(metadata[f"{arm}_pixels"])
        actual_pixels = int(source_mask.sum())
        if actual_pixels != expected_pixels:
            raise ValueError(
                f"Mask-cache pixel mismatch for {chunk_id}/{arm}: "
                f"{actual_pixels} != {expected_pixels}"
            )
        if actual_pixels > 0 and not resized_mask.any():
            raise RuntimeError(
                f"Nonempty source EEF mask vanished after resize for {chunk_id}/{arm}: "
                f"{source_size} -> {width}x{height}"
            )
        if resized_mask.any():
            masks[obj_id] = resized_mask

    if not masks:
        raise RuntimeError(f"Both bound EEF masks are empty for {chunk_id}")
    if 1 in masks and 2 in masks and np.logical_and(masks[1], masks[2]).any():
        raise RuntimeError(f"Bound EEF masks overlap after resize for {chunk_id}")
    return masks, metadata


def scalar_logit(value: Any) -> float:
    array = value.detach().float().cpu().numpy().reshape(-1)
    if array.size != 1:
        raise ValueError(f"Expected scalar SAM3 object score, got {array.shape}")
    return float(array[0])


def detections_from_sam3_state(
    state: dict[str, Any],
    *,
    prompt: str,
    confidence_threshold: float,
    torch_module: Any,
) -> list[Detection]:
    boxes = state["boxes"]
    scores = state["scores"]
    if isinstance(boxes, torch_module.Tensor):
        # NumPy cannot represent BF16; FP32 promotion is exact for BF16 values.
        if boxes.dtype == torch_module.bfloat16:
            boxes = boxes.float()
        boxes = boxes.detach().cpu().numpy()
    if isinstance(scores, torch_module.Tensor):
        if scores.dtype == torch_module.bfloat16:
            scores = scores.float()
        scores = scores.detach().cpu().numpy()

    detections: list[Detection] = []
    for box, score in zip(boxes, scores):
        score_float = float(score)
        if score_float < confidence_threshold:
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        detections.append(
            Detection(
                box=(x1, y1, x2, y2),
                score=score_float,
                center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                prompt=prompt,
            )
        )
    return detections


def resolve_sam3_paths(cfg: Any) -> tuple[Path, Path]:
    model_dir = Path(cfg.sam3_model_dir)
    checkpoint_path = Path(cfg.sam3_checkpoint_path)
    bpe_path = Path(cfg.sam3_bpe_path)
    missing = [str(path) for path in (model_dir, checkpoint_path, bpe_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing SAM3 assets: " + ", ".join(missing))
    return checkpoint_path, bpe_path


def resolve_sam3_source_dir(source_dir: str | Path) -> Path:
    path = Path(source_dir)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def add_sam3_source_dir(source_dir: Path) -> None:
    source_path = str(source_dir)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)


def ensure_sam3_module_name_available(source_dir: Path) -> None:
    loaded_module = sys.modules.get("sam3")
    if loaded_module is None:
        return
    loaded_file = Path(loaded_module.__file__).resolve()
    expected_root = source_dir.resolve()
    if expected_root not in loaded_file.parents:
        raise RuntimeError(
            f"Module name 'sam3' is already loaded from {loaded_file}, expected {expected_root}"
        )


def resize_frames_with_ffmpeg(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    input_height, input_width = frames.shape[1:3]
    if input_width == width and input_height == height:
        return frames

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{input_width}x{input_height}",
        "-i",
        "-",
        "-vf",
        f"scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    completed = subprocess.run(
        cmd,
        input=frames.tobytes(),
        check=True,
        stdout=subprocess.PIPE,
    )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape((len(frames), height, width, 3))


def nms_detections(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    if not detections:
        return []

    remaining = sorted(
        range(len(detections)),
        key=lambda index: detections[index].score,
        reverse=True,
    )
    keep: list[int] = []
    while remaining:
        current = remaining.pop(0)
        keep.append(current)
        remaining = [
            index
            for index in remaining
            if box_iou(detections[current].box, detections[index].box) < iou_threshold
        ]
    return [detections[index] for index in keep]


def box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0
