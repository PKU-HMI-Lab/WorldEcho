"""Shared helpers for correct Accelerate gradient accumulation."""

from __future__ import annotations

from collections import defaultdict
from numbers import Number
from typing import Any


def backward_and_optimizer_step(
    *,
    accelerator,
    model,
    optimizer,
    lr_scheduler,
    loss,
    gradient_clipping,
    diagnostics: dict[str, float] | None = None,
) -> bool:
    """Backpropagate one microbatch and update only at the sync boundary."""
    accelerator.backward(loss)
    did_optimizer_step = bool(accelerator.sync_gradients)
    total_norm = None

    if did_optimizer_step and gradient_clipping is not None:
        total_norm = accelerator.clip_grad_norm_(model.parameters(), gradient_clipping)

    optimizer.step()
    if did_optimizer_step and diagnostics is not None:
        if total_norm is None:
            get_global_grad_norm = getattr(model, "get_global_grad_norm", None)
            if callable(get_global_grad_norm):
                total_norm = get_global_grad_norm()
        if total_norm is not None:
            if hasattr(total_norm, "detach"):
                total_norm = total_norm.detach().float().item()
            grad_norm = float(total_norm)
            diagnostics["grad_norm_preclip"] = grad_norm
            if gradient_clipping is not None:
                diagnostics["grad_norm_clipped"] = float(grad_norm > float(gradient_clipping))

    if did_optimizer_step and lr_scheduler is not None:
        lr_scheduler.step()

    # AcceleratedOptimizer.zero_grad() is a no-op on non-sync microbatches.
    # Placing it after step preserves all accumulated gradients while still
    # clearing them immediately after a real optimizer update.
    optimizer.zero_grad()
    return did_optimizer_step


class AccumulationMetricWindow:
    """Aggregate microbatch metrics into one optimizer-step record."""

    def __init__(self) -> None:
        self._numeric_sums: dict[str, float] = defaultdict(float)
        self._latest_values: dict[str, Any] = {}
        self._microbatches = 0
        self._data_time = 0.0
        self._model_time = 0.0

    def add(self, metrics: dict[str, Any], *, data_time: float, model_time: float) -> None:
        self._microbatches += 1
        self._data_time += float(data_time)
        self._model_time += float(model_time)
        for key, value in metrics.items():
            if isinstance(value, Number):
                self._numeric_sums[key] += float(value)
            else:
                self._latest_values[key] = value

    def pop(self) -> dict[str, Any]:
        if self._microbatches == 0:
            raise RuntimeError("Cannot pop an empty accumulation metric window")

        metrics = dict(self._latest_values)
        metrics.update({key: value / self._microbatches for key, value in self._numeric_sums.items()})
        metrics["data_time"] = self._data_time
        metrics["model_time"] = self._model_time
        self.reset()
        return metrics

    def reset(self) -> None:
        self._numeric_sums.clear()
        self._latest_values.clear()
        self._microbatches = 0
        self._data_time = 0.0
        self._model_time = 0.0
