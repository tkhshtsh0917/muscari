"""Trainer callbacks that move a number on a loss during training.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

import warnings
from typing import Any

from transformers import TrainerCallback

SCHEDULER_TYPES = ("linear", "quadratic")


class WeightWarmup(TrainerCallback):
    """Raises a number on a loss from zero to its value over the first ``warmup_ratio`` of the steps.

    ``attribute`` names the number, for example ``"factor"`` of a ``TokenPenalty``. At step
    ``s`` of ``n`` it is ``value * min(1, s / (warmup_ratio * n))``, squared for
    ``scheduler_type="quadratic"``: the shapes and the argument names of Sentence Transformers'
    ``SpladeRegularizerWeightSchedulerCallback``, which moves the regulariser weights of
    ``SpladeLoss`` only.

    Raises:
        ValueError: if ``warmup_ratio`` is outside (0, 1] or ``scheduler_type`` is unknown.
    """

    def __init__(self, loss: Any, attribute: str, warmup_ratio: float, scheduler_type: str = "quadratic") -> None:
        if not 0 < warmup_ratio <= 1:
            raise ValueError("The warmup_ratio must be in (0, 1].")
        if scheduler_type not in SCHEDULER_TYPES:
            raise ValueError(f"scheduler_type must be one of {SCHEDULER_TYPES}, got {scheduler_type!r}.")
        self.loss, self.attribute = loss, attribute
        self.warmup_ratio, self.scheduler_type = warmup_ratio, scheduler_type
        self.value = float(getattr(loss, attribute))

    def value_at(self, step: int, max_steps: int) -> float:
        progress = min(1.0, step / max(1.0, max_steps * self.warmup_ratio))
        return self.value * (progress**2 if self.scheduler_type == "quadratic" else progress)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        setattr(self.loss, self.attribute, self.value_at(state.global_step, state.max_steps))

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        setattr(self.loss, self.attribute, self.value)


class LossScaleSchedule(TrainerCallback):
    """Deprecated: moves the scale of a contrastive loss from ``start`` to ``end`` during training.

    It warns with a ``FutureWarning`` and will be removed in muscari 2.0. The schedule is this
    project's own, and in its small runs the result equalled that of training at the final scale
    throughout: give the loss that ``scale`` instead (``--loss-scale`` in ``examples/train_retriever``).

    The scale multiplies the scores inside the loss, so it acts like an inverse temperature. The
    path is geometric: after a fraction ``p`` of the first ``warmup_ratio`` of the steps the scale
    is ``start * (end / start) ** p``, and it stays at ``end`` afterwards. ``loss`` is any object
    with a ``scale`` attribute that is read at every forward pass.
    """

    def __init__(self, loss: Any, start: float, end: float, warmup_ratio: float = 1.0) -> None:
        if start <= 0 or end <= 0 or not 0 < warmup_ratio <= 1:
            raise ValueError("The scales must be positive and the warmup_ratio must be in (0, 1].")
        warnings.warn(
            "LossScaleSchedule (--loss-scale-end of examples/train_retriever) is deprecated and will be removed in "
            "muscari 2.0. Train at the final scale throughout: the schedule gave the same result.",
            FutureWarning,
            stacklevel=2,
        )
        self.loss, self.start, self.end, self.warmup_ratio = loss, start, end, warmup_ratio

    def scale_at(self, step: int, max_steps: int) -> float:
        progress = min(1.0, step / max(1.0, max_steps * self.warmup_ratio))
        return float(self.start * (self.end / self.start) ** progress)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.loss.scale = self.scale_at(state.global_step, state.max_steps)
