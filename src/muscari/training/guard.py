"""A trainer callback that warns, or stops training, when the training loss jumps away from its best.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

import logging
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
    lowest mean, and a lowest mean of 0 or below raises nothing. The alarm is raised once: it is logged as a warning, recorded in ``alarm``, and
    with ``action="stop"`` ends training. Any limit on the number of saved checkpoints is lifted
    then (``save_total_limit = None``), so the checkpoints from before the jump stay on disk.

    The defaults (``ratio=2.0``, ``min_gap=0``) gave no miss and one false alarm on 64 training
    runs of this project's recipes (both heads, contrastive and distillation losses), with the
    loss logged every 100 steps. The five runs it had to catch were all SAE heads trained with
    the contrastive loss alone; other ways of breaking a run were not seen, so it is not known
    whether they would be caught. Logging steps longer than ``window`` give windows as long as
    the logging steps. On a resumed run the windows are rebuilt from the trainer's log history.

    Raises:
        ValueError: if ``window`` is not positive, ``ratio`` is below 1, ``min_gap`` is negative
            or ``action`` is unknown.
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
        if window < 1 or ratio < 1 or min_gap < 0:
            raise ValueError("window must be positive, ratio at least 1 and min_gap not negative.")
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action!r}.")

        self.key, self.window, self.ratio, self.min_gap = key, window, ratio, min_gap
        self.start_step, self.action = start_step, action
        self.windows: list[tuple[int, float]] = []
        self.alarm: dict[str, float | int] | None = None
        self._pending: list[tuple[int, float]] = []  # (steps covered, value) not yet in a window
        self._last_step = 0
        self._best: float | None = None

    def observe(self, step: int, value: float) -> bool:
        """Take the mean ``value`` of the steps up to ``step``; True if this raises the alarm."""
        covered, self._last_step = step - self._last_step, step
        if covered <= 0:
            return False
        self._pending.append((covered, value))
        steps = sum(count for count, _ in self._pending)
        if steps < self.window:
            return False

        mean = sum(count * part for count, part in self._pending) / steps
        self._pending = []
        self.windows.append((step, mean))
        if step <= self.start_step:
            return False
        # A ratio to a lowest mean of 0 or below means nothing (a loss switched off, or one that can be negative).
        if self._best is not None and self._best > 0 and self.alarm is None:
            if mean >= self.ratio * self._best and mean - self._best >= self.min_gap:
                self.alarm = {"step": step, "value": mean, "best": self._best}
                return True
        self._best = mean if self._best is None else min(self._best, mean)
        return False

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        for entry in state.log_history:
            if self.key in entry and "step" in entry:
                self.observe(int(entry["step"]), float(entry[self.key]))

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or self.key not in logs or not self.observe(state.global_step, float(logs[self.key])):
            return
        assert self.alarm is not None
        logger.warning(
            "The %s of the %d steps up to step %d (%.4f) is at least %.1f times its lowest earlier mean (%.4f).",
            self.key,
            self.window,
            self.alarm["step"],
            self.alarm["value"],
            self.ratio,
            self.alarm["best"],
        )
        args.save_total_limit = None
        if self.action == "stop":
            control.should_training_stop = True

    def report(self) -> dict[str, Any]:
        """The settings, the window means and the alarm, for a record of the run."""
        settings = {"key": self.key, "window": self.window, "ratio": self.ratio, "min_gap": self.min_gap}
        settings |= {"start_step": self.start_step, "action": self.action}
        return {**settings, "alarm": self.alarm, "windows": [list(pair) for pair in self.windows]}
