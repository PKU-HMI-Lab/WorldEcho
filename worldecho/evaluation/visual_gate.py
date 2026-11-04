from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from omegaconf import DictConfig

from worldecho.records import ChunkRecord, PredictionRecord

VISUAL_GATE_CHECK_NAMES = (
    "image_quality",
    "motion_smoothness",
    "eef_visibility",
    "arm_integrity",
)


@dataclass(frozen=True)
class VisualGateCheckResult:
    enabled: bool
    passed: bool
    skipped: bool
    reason: str | None
    score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualGateRuntime:
    image_quality_model: Any | None = None
    motion_smoothness_model: Any | None = None
    eef_visibility_detector: Any | None = None
    eef_visibility_mask_tracker: Any | None = None
    arm_integrity_model: Any | None = None


@dataclass(frozen=True)
class VisualGateResult:
    passed: bool
    metrics: dict


@dataclass(frozen=True)
class VisualGateStep:
    name: str
    cfg: DictConfig
    run: Callable[
        [ChunkRecord, PredictionRecord, DictConfig, VisualGateRuntime],
        dict[str, Any],
    ]


@dataclass(frozen=True)
class VisualGateRunner:
    cfg: DictConfig
    runtime: VisualGateRuntime

    def run(self, chunk: ChunkRecord, prediction: PredictionRecord) -> VisualGateResult:
        if not self.cfg.enabled:
            return VisualGateResult(
                passed=True,
                metrics={
                    "enabled": False,
                    "passed": True,
                    "short_circuit": False,
                    "chunk_id": chunk.chunk_id,
                    "video_path": prediction.video_path,
                    "checks": {},
                },
            )

        checks: dict[str, dict[str, Any]] = {}
        failed_by: str | None = None
        for step in self.steps():
            if failed_by is not None and self.cfg.short_circuit and step.cfg.enabled:
                checks[step.name] = _short_circuited(failed_by, step.cfg)
                continue

            check = step.run(chunk, prediction, step.cfg, self.runtime)
            checks[step.name] = check
            if not check["passed"]:
                failed_by = step.name

        passed = all(check["passed"] for check in checks.values())
        return VisualGateResult(
            passed=passed,
            metrics={
                "enabled": True,
                "passed": passed,
                "short_circuit": bool(self.cfg.short_circuit),
                "chunk_id": chunk.chunk_id,
                "video_path": prediction.video_path,
                "checks": checks,
            },
        )

    def steps(self) -> tuple[VisualGateStep, ...]:
        return (
            VisualGateStep(
                name="image_quality",
                cfg=self.cfg.image_quality,
                run=_run_image_quality_gate,
            ),
            VisualGateStep(
                name="motion_smoothness",
                cfg=self.cfg.motion_smoothness,
                run=_run_motion_smoothness_gate,
            ),
            VisualGateStep(
                name="eef_visibility",
                cfg=self.cfg.eef_visibility,
                run=_run_eef_visibility_gate,
            ),
            VisualGateStep(
                name="arm_integrity",
                cfg=self.cfg.arm_integrity,
                run=_run_arm_integrity_gate,
            ),
        )


def run_visual_gate(
    chunk: ChunkRecord,
    prediction: PredictionRecord,
    cfg: DictConfig,
    runtime: VisualGateRuntime,
) -> VisualGateResult:
    return VisualGateRunner(cfg=cfg, runtime=runtime).run(chunk, prediction)


def _not_enabled_or_ready(name: str, enabled: bool) -> dict[str, Any]:
    if enabled:
        raise NotImplementedError(f"visual_gate.{name} is configured but not integrated yet")
    return VisualGateCheckResult(
        enabled=False,
        passed=True,
        skipped=True,
        reason="disabled",
    ).to_dict()


def _short_circuited(failed_by: str, cfg: DictConfig) -> dict[str, Any]:
    details: dict[str, Any] = {"short_circuited_by": failed_by}
    if "threshold" in cfg:
        details["threshold"] = float(cfg.threshold)
    return VisualGateCheckResult(
        enabled=True,
        passed=True,
        skipped=True,
        reason=f"short_circuited_by:{failed_by}",
        details=details,
    ).to_dict()


def _run_image_quality_gate(
    _chunk: ChunkRecord,
    prediction: PredictionRecord,
    cfg: DictConfig,
    runtime: VisualGateRuntime,
) -> dict[str, Any]:
    if not cfg.enabled:
        return _not_enabled_or_ready("image_quality", False)

    from worldecho.evaluation.gates.image_quality import (
        compute_image_quality,
        load_image_quality_model,
    )

    if runtime.image_quality_model is None:
        runtime.image_quality_model = load_image_quality_model(cfg)
    result = compute_image_quality(prediction.video_path, cfg, runtime.image_quality_model)
    return VisualGateCheckResult(
        enabled=True,
        passed=result.passed,
        skipped=False,
        reason=None,
        score=result.score,
        details=result.to_dict(),
    ).to_dict()


def _run_motion_smoothness_gate(
    _chunk: ChunkRecord,
    prediction: PredictionRecord,
    cfg: DictConfig,
    runtime: VisualGateRuntime,
) -> dict[str, Any]:
    if not cfg.enabled:
        return _not_enabled_or_ready("motion_smoothness", False)

    from worldecho.evaluation.gates.motion import (
        compute_motion_smoothness,
        load_vfimamba_model,
    )

    if runtime.motion_smoothness_model is None:
        runtime.motion_smoothness_model = load_vfimamba_model(cfg)
    result = compute_motion_smoothness(
        prediction.video_path,
        cfg,
        runtime.motion_smoothness_model,
    )
    return VisualGateCheckResult(
        enabled=True,
        passed=result.passed,
        skipped=result.skipped,
        reason=result.reason,
        score=result.score,
        details=result.to_dict(),
    ).to_dict()


def _run_eef_visibility_gate(
    chunk: ChunkRecord,
    prediction: PredictionRecord,
    cfg: DictConfig,
    runtime: VisualGateRuntime,
) -> dict[str, Any]:
    if not cfg.enabled:
        return _not_enabled_or_ready("eef_visibility", False)

    from worldecho.evaluation.gates.eef_visibility import (
        LEGACY_TEXT_SAM3_METHOD,
        MASK_TRACK_T8_N16_METHOD,
        TEXT_DETECT_UNION_METHOD,
        compute_eef_visibility,
        compute_mask_track_eef_visibility,
        compute_text_detect_union_eef_visibility,
        load_sam3_detector,
        load_sam3_mask_tracker,
    )

    method = str(cfg.method)
    if method == MASK_TRACK_T8_N16_METHOD:
        if runtime.eef_visibility_mask_tracker is None:
            runtime.eef_visibility_mask_tracker = load_sam3_mask_tracker(cfg)
        result = compute_mask_track_eef_visibility(
            prediction.video_path,
            chunk.chunk_id,
            cfg,
            runtime.eef_visibility_mask_tracker,
        )
    elif method == LEGACY_TEXT_SAM3_METHOD:
        if runtime.eef_visibility_detector is None:
            runtime.eef_visibility_detector = load_sam3_detector(cfg)
        result = compute_eef_visibility(
            prediction.video_path,
            cfg,
            runtime.eef_visibility_detector,
        )
    elif method == TEXT_DETECT_UNION_METHOD:
        if runtime.eef_visibility_detector is None:
            runtime.eef_visibility_detector = load_sam3_detector(cfg)
        if runtime.eef_visibility_mask_tracker is None:
            runtime.eef_visibility_mask_tracker = load_sam3_mask_tracker(cfg)
        result = compute_text_detect_union_eef_visibility(
            prediction.video_path,
            chunk.chunk_id,
            cfg,
            runtime.eef_visibility_detector,
            runtime.eef_visibility_mask_tracker,
        )
    else:
        raise ValueError(
            f"Unsupported visual_gate.eef_visibility.method={method!r}; expected "
            f"{MASK_TRACK_T8_N16_METHOD!r}, {LEGACY_TEXT_SAM3_METHOD!r} or "
            f"{TEXT_DETECT_UNION_METHOD!r}"
        )

    return VisualGateCheckResult(
        enabled=True,
        passed=result.passed,
        skipped=False,
        reason=None,
        score=result.detectability,
        details=result.to_dict() | {"method": method},
    ).to_dict()


def _run_arm_integrity_gate(
    _chunk: ChunkRecord,
    prediction: PredictionRecord,
    cfg: DictConfig,
    runtime: VisualGateRuntime,
) -> dict[str, Any]:
    if not cfg.enabled:
        return _not_enabled_or_ready("arm_integrity", False)

    from worldecho.evaluation.gates.arm_integrity import (
        compute_arm_integrity,
        load_arm_integrity_model,
    )

    if runtime.arm_integrity_model is None:
        runtime.arm_integrity_model = load_arm_integrity_model(cfg)
    result = compute_arm_integrity(
        prediction.video_path,
        cfg,
        runtime.arm_integrity_model,
    )
    return VisualGateCheckResult(
        enabled=True,
        passed=result.passed,
        skipped=False,
        reason=result.reason,
        score=result.score,
        details=result.to_dict(),
    ).to_dict()
