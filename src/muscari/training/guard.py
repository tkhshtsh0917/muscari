"""A trainer callback that warns, or stops training, when the training loss jumps away from its best."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from typing import Any

from transformers import TrainerCallback

logger = logging.getLogger(__name__)
ACTIONS = ("warn", "stop")


class DivergenceGuard(TrainerCallback):
    """Watches a logged loss in windows of ``window`` steps and raises an alarm when it jumps.

    The logged values of ``key`` (the mean over each logging interval) are pooled into windows
    of at least ``window`` steps, weighted by the steps each value covers. A window that ends
    after ``start_step`` raises the alarm if its mean is at least ``ratio`` times the lowest
    earlier window mean and at least ``min_gap`` above it; the first such window only sets the
    lowest mean. Window means of 0 or below neither raise the alarm nor become the lowest mean,
    so a loss that is switched off, or a value the trainer replaced with 0, does not disarm it.
    A logged value that is not finite raises the alarm at once.

    The alarm is raised once: it is logged as a warning, recorded in ``alarm``, and with
    ``action="stop"`` ends training. Any limit on the number of saved checkpoints is lifted then
    (``save_total_limit = None``), so the checkpoints from before the jump stay on disk, and a
    checkpoint is saved at the step of the alarm, whose log history holds it. That save is asked
    for whatever ``save_strategy`` says, also when it is ``"no"``.

    At the start of training the windows are rebuilt from the trainer's log history, so a resumed
    run continues where it was. If that history already holds the alarm, the warning is logged
    again and the limit lifted again; with ``action="stop"`` training is asked to stop, which the
    trainer checks after its first step. The trainers of Transformers and Sentence Transformers
    replace a loss that is not finite by the mean of its logging interval so far, or by 0, unless
    ``logging_nan_inf_filter=False``; set that for the guard to see such a loss.

    Raises:
        ValueError: if ``window`` is not positive, ``ratio`` is not a finite number above 1,
            ``min_gap`` is negative or not finite, ``start_step`` is negative or ``action`` is unknown.
    """

    def __init__(
        self,
        key: str = "base_loss",
        window: int = 100,
        ratio: float = 2.0,
        min_gap: float = 0.0,
        start_step: int = 0,
        action: str = "warn",
    ) -> None:
        if window < 1 or not (math.isfinite(ratio) and ratio > 1) or not (math.isfinite(min_gap) and min_gap >= 0):
            raise ValueError("window must be positive, ratio a finite number above 1 and min_gap finite, not negative.")
        if start_step < 0 or action not in ACTIONS:
            raise ValueError(f"start_step must not be negative and action one of {ACTIONS}.")

        self.key, self.window, self.ratio, self.min_gap = key, window, ratio, min_gap
        self.start_step, self.action = start_step, action
        self.reset()

    def reset(self) -> None:
        """Forget the windows and the alarm, as before the first log of a run."""
        self.windows: list[tuple[int, float]] = []
        self.alarm: dict[str, Any] | None = None
        self._pending: list[tuple[int, float]] = []  # (steps covered, value) not yet in a window
        self._last_step = 0
        self._best: float | None = None
        self._told_missing = False

    def observe(self, step: int, value: float) -> bool:
        """Take the mean ``value`` of the steps since the last value, up to ``step``; True if this raises the alarm."""
        if step <= self._last_step:
            return False

        covered, start, self._last_step = step - self._last_step, self._last_step, step

        if not math.isfinite(value):
            return self._raise(step, step - start, value, "not finite")

        self._pending.append((covered, value))
        steps = sum(count for count, _ in self._pending)
        if steps < self.window:
            return False

        mean = sum(count * part for count, part in self._pending) / steps
        self._pending = []
        self.windows.append((step, mean))
        return step > self.start_step and self._judge(step, steps, mean)

    def _judge(self, step: int, steps: int, mean: float) -> bool:
        """Compare a window after the start with the lowest earlier one, then let it lower that."""
        if mean <= 0:
            return False

        best = self._best
        self._best = mean if best is None else min(best, mean)
        if best is not None and mean >= self.ratio * best and mean - best >= self.min_gap:
            return self._raise(step, steps, mean, "ratio")
        return False

    def _raise(self, step: int, steps: int, value: float, reason: str) -> bool:
        """Record the alarm unless one was raised before; True if this one is new."""
        if self.alarm is not None:
            return False

        self.alarm = {"step": step, "steps": steps, "value": value, "best": self._best, "reason": reason}
        return True

    def rebuild(self, log_history: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
        """Start afresh and replay a trainer's log history; the alarm it holds, if any."""
        self.reset()

        for entry in log_history:
            if self.key in entry and "step" in entry:
                self.observe(int(entry["step"]), float(entry[self.key]))
        return self.alarm

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Rebuild the windows from the log history; act again on an alarm it already holds."""
        if self.rebuild(state.log_history) is not None:
            self._act(args, control, "before this start")

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Take a training log; warn once if it lacks the watched loss."""
        if not logs or "loss" not in logs:
            return

        if self.key not in logs:
            if not self._told_missing:
                logger.warning("The training log has no %s; the divergence guard watches nothing.", self.key)
                self._told_missing = True
            return

        if self.observe(state.global_step, float(logs[self.key])):
            self._act(args, control, "now")
            control.should_save = True

    def _act(self, args: Any, control: Any, when: str) -> None:
        """Log the alarm, keep every checkpoint from here on and, with ``stop``, end training."""
        alarm = self.alarm
        assert alarm is not None
        if alarm["reason"] == "not finite":
            logger.warning("The %s logged at step %d is %s (%s).", self.key, alarm["step"], alarm["value"], when)
        else:
            logger.warning(
                "The %s of the %d steps up to step %d (%.4f) is at least %g times its lowest earlier mean (%.4f) (%s).",
                self.key,
                alarm["steps"],
                alarm["step"],
                alarm["value"],
                self.ratio,
                alarm["best"],
                when,
            )

        args.save_total_limit = None
        if self.action == "stop":
            control.should_training_stop = True

    def report(self) -> dict[str, Any]:
        """The settings, the window means and the alarm, for a record of the run."""
        settings = {"key": self.key, "window": self.window, "ratio": self.ratio, "min_gap": self.min_gap}
        settings |= {"start_step": self.start_step, "action": self.action}
        return {**settings, "alarm": self.alarm, "windows": [list(pair) for pair in self.windows]}
