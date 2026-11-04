from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worldecho._video import read_video_rgb

PROMPT = (
    "You are evaluating a robot manipulation video sampled as still frames.\n"
    "Decide whether the robot arm is structurally intact and fully visible in most frames.\n"
    'Return exactly one JSON object: {"arm_intact": true or false, "reason": "one sentence"}\n'
    "Do not include markdown, code fences, or reasoning outside the JSON object.\n"
    "- true: the complete robot arm structure is clearly visible in most frames.\n"
    "- false: the robot arm is missing, severely cut off, visibly broken, or not visible in most frames."
)


@dataclass
class ArmIntegrityModel:
    model: Any
    processor: Any


@dataclass(frozen=True)
class ArmIntegrityResult:
    passed: bool
    intact: bool
    score: float
    reason: str
    raw_response: str
    frames: int
    sampled_frames: int
    frame_indices: tuple[int, ...]
    model_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_arm_integrity_model(cfg: Any) -> ArmIntegrityModel:
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for arm_integrity")

    model_kwargs = {"dtype": resolve_torch_dtype(cfg.torch_dtype, torch)}
    if cfg.device_map is not None:
        model_kwargs["device_map"] = cfg.device_map

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        **model_kwargs,
    )
    if cfg.device_map is None:
        model.to(device)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()
    processor = AutoProcessor.from_pretrained(cfg.model_path, local_files_only=True)
    return ArmIntegrityModel(model=model, processor=processor)


def compute_arm_integrity(
    video_path: str | Path,
    cfg: Any,
    runtime: ArmIntegrityModel,
) -> ArmIntegrityResult:
    from PIL import Image
    import torch

    frames, _ = read_video_rgb(video_path)
    frame_indices = sample_frame_indices(len(frames), int(cfg.num_frames))
    pil_frames = [Image.fromarray(frames[index]) for index in frame_indices]
    messages = build_arm_integrity_messages(pil_frames)

    inputs = runtime.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_device = model_input_device(runtime.model)
    inputs = inputs.to(input_device)

    with torch.inference_mode():
        generated_ids = runtime.model.generate(
            **inputs,
            max_new_tokens=int(cfg.max_new_tokens),
            do_sample=False,
            eos_token_id=runtime.processor.tokenizer.eos_token_id,
            pad_token_id=runtime.processor.tokenizer.pad_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    raw_response = runtime.processor.batch_decode(
        generated_ids[:, input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    intact, reason = parse_arm_integrity_response(raw_response)
    return ArmIntegrityResult(
        passed=intact,
        intact=intact,
        score=1.0 if intact else 0.0,
        reason=reason,
        raw_response=raw_response,
        frames=int(len(frames)),
        sampled_frames=int(len(frame_indices)),
        frame_indices=frame_indices,
        model_path=str(cfg.model_path),
    )


def build_arm_integrity_messages(pil_frames: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                *[{"type": "image", "image": image} for image in pil_frames],
                {"type": "text", "text": PROMPT},
            ],
        }
    ]


def sample_frame_indices(frame_count: int, requested_frames: int) -> tuple[int, ...]:
    if frame_count <= 0:
        raise ValueError("arm_integrity requires at least one video frame")
    if requested_frames <= 0:
        raise ValueError("arm_integrity.num_frames must be positive")

    sampled_frames = min(frame_count, requested_frames)
    return tuple(int(index) for index in np.linspace(0, frame_count - 1, sampled_frames, dtype=int))


def parse_arm_integrity_response(raw_response: str) -> tuple[bool, str]:
    text = strip_json_code_fence(raw_response.strip())
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("arm_integrity response must be a JSON object")
    if type(parsed.get("arm_intact")) is not bool:
        raise ValueError("arm_integrity.arm_intact must be a JSON boolean")
    if not isinstance(parsed.get("reason"), str):
        raise ValueError("arm_integrity.reason must be a JSON string")
    return parsed["arm_intact"], parsed["reason"]


def strip_json_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text

    fenced = text.split("```")[1].strip()
    if fenced.startswith("json"):
        return fenced[4:].strip()
    return fenced


def resolve_torch_dtype(torch_dtype: str, torch_module: Any) -> Any:
    if torch_dtype == "auto":
        return "auto"
    if torch_dtype == "bf16":
        return torch_module.bfloat16
    if torch_dtype == "fp16":
        return torch_module.float16
    if torch_dtype == "fp32":
        return torch_module.float32
    raise ValueError(f"unsupported arm_integrity.torch_dtype: {torch_dtype}")


def model_input_device(model: Any) -> Any:
    return next(model.parameters()).device
