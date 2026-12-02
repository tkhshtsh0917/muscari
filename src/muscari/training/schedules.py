"""Trainer callbacks that move a number on a loss during training.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from typing import Any

from transformers import TrainerCallback


class WeightWarmup(TrainerCallback):
    """Raises a number on a loss from zero to its value, quadratically, over the first ``share`` of the steps.

    ``attribute`` names the number, for example ``"factor"`` of a ``TokenPenalty``. At step
    ``s`` of ``n`` it is ``value * min(1, s / (share * n)) ** 2``, the shape Sentence
    Transformers uses for the regulariser weights of ``SpladeLoss``.
    """

    def __init__(self, loss: Any, attribute: str, share: float) -> None:
        if not 0 < share <= 1:
            raise ValueError("The share must be in (0, 1].")
        self.loss, self.attribute, self.share = loss, attribute, share
        self.value = float(getattr(loss, attribute))

    def value_at(self, step: int, max_steps: int) -> float:
        return self.value * min(1.0, step / max(1.0, max_steps * self.share)) ** 2

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        setattr(self.loss, self.attribute, self.value_at(state.global_step, state.max_steps))

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        setattr(self.loss, self.attribute, self.value)


class LossScaleSchedule(TrainerCallback):
    """Moves the scale of a contrastive loss from ``start`` to ``end`` over the first ``share`` of the steps.

    The scale multiplies the scores inside the loss, so it acts like an inverse temperature. The
    path is geometric: after a fraction ``p`` of the scheduled steps the scale is
    ``start * (end / start) ** p``, and it stays at ``end`` afterwards. ``loss`` is any object
    with a ``scale`` attribute that is read at every forward pass.

    No published recipe schedules this scale. In this project's own small runs the result of a
    schedule equalled the result of training at the final scale throughout.
    """

    def __init__(self, loss: Any, start: float, end: float, share: float = 1.0) -> None:
        if start <= 0 or end <= 0 or not 0 < share <= 1:
            raise ValueError("The scales must be positive and the share must be in (0, 1].")
        self.loss, self.start, self.end, self.share = loss, start, end, share

    def scale_at(self, step: int, max_steps: int) -> float:
        progress = min(1.0, step / max(1.0, max_steps * self.share))
        return float(self.start * (self.end / self.start) ** progress)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.loss.scale = self.scale_at(state.global_step, state.max_steps)
