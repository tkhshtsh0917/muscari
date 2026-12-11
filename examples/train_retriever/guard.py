"""The divergence guard of a recipe run: its options, the logging and checkpoints it needs, and the callback."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

from muscari.training.guard import ACTIONS, DivergenceGuard

from .loss import uses_teacher

ALARM_FILE = "divergence-alarm.json"


def _positive_int(text: str) -> int:
    """An integer of at least 1, for argparse."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _ratio(text: str) -> float:
    """A finite number above 1, for argparse."""
    value = float(text)
    if not (math.isfinite(value) and value > 1):
        raise argparse.ArgumentTypeError(f"must be a finite number above 1, got {text}")
    return value


def _gap(text: str) -> float:
    """A finite number of at least 0, for argparse."""
    value = float(text)
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"must be a finite number, not negative, got {text}")
    return value


def add_guard_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of the guard, checked when they are read, before any model or data is loaded."""
    group = parser.add_argument_group("divergence guard")
    group.add_argument(
        "--divergence-guard",
        choices=("off", *ACTIONS),
        default=None,
        help="watch the contrastive loss in windows and warn or stop when it jumps (default: warn if there is one)",
    )
    group.add_argument("--guard-window", type=_positive_int, default=100, help="steps per window of the guard")
    group.add_argument(
        "--guard-ratio",
        type=_ratio,
        default=2.0,
        help="alarm when a window's mean is this many times the lowest earlier one (above 1)",
    )
    group.add_argument("--guard-min-gap", type=_gap, default=0.0, help="and at least this much above it")
    group.add_argument(
        "--guard-keep",
        type=_positive_int,
        default=1,
        metavar="N",
        help="checkpoints kept (default 1); after an alarm none is deleted",
    )


def _action(args: argparse.Namespace) -> str:
    """``--divergence-guard`` as given, ``warn`` when it was not."""
    return args.divergence_guard or "warn"


def watches(args: argparse.Namespace) -> bool:
    """Whether the guard watches: not when it is off, nor when a teacher runs without the contrastive loss."""
    if _action(args) == "off":
        return False

    return not (uses_teacher(args) and args.contrastive_weight == 0)


def logging_steps(args: argparse.Namespace) -> int:
    """A log line every twentieth of the run, and at least once per window when the guard watches."""
    steps = max(1, args.max_steps // 20)
    return min(steps, args.guard_window) if watches(args) else steps


class RecordedGuard(DivergenceGuard):
    """The guard of a run, which also writes its alarm to ``path`` so that a second start finds it.

    The file holds the alarm (step, steps, value, best, reason) and the action; a value that is
    not finite is written as null, as in ``results.json``. An existing file is not overwritten.
    """

    def __init__(self, path: Path, **settings: Any) -> None:
        super().__init__(**settings)
        self.path = path

    def _record(self) -> None:
        """Write the alarm, once, if there is one and no file yet."""
        if self.alarm is None or self.path.exists():
            return

        alarm = {**self.alarm, "action": self.action}
        alarm = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in alarm.items()
        }
        self.path.write_text(json.dumps(alarm, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Rebuild the windows from the log history, and record an alarm found there."""
        super().on_train_begin(args, state, control, **kwargs)
        self._record()

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Take a training log, and record an alarm it raises before the trainer saves."""
        super().on_log(args, state, control, logs=logs, **kwargs)
        self._record()


def build_guard(args: argparse.Namespace, out: Path) -> DivergenceGuard | None:
    """The callback, watching from the end of the learning-rate warmup; None when it has nothing to watch.

    A warning is given only when the guard was asked for and has nothing to watch.
    """
    if args.divergence_guard in ACTIONS and not watches(args):
        warnings.warn("--contrastive-weight 0 leaves no contrastive loss to watch; the guard is off.", stacklevel=2)
    if not watches(args):
        return None

    return RecordedGuard(
        out / ALARM_FILE,
        window=args.guard_window,
        ratio=args.guard_ratio,
        min_gap=args.guard_min_gap,
        start_step=int(args.max_steps * args.warmup_ratio),
        action=_action(args),
    )


def earlier_alarm(out: Path) -> dict[str, Any] | None:
    """The alarm an earlier start of the run in ``out`` recorded, whatever the guard's settings now.

    Raises:
        SystemExit: the file is not the JSON the guard writes.
    """
    path = out / ALARM_FILE
    if not path.exists():
        return None

    try:
        alarm = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} cannot be read ({error}); delete it to start the run without an alarm.") from error
    return alarm


def checkpoints_kept(args: argparse.Namespace, alarm: dict[str, Any] | None) -> int | None:
    """``--guard-keep`` checkpoints; all of them (None) once an alarm was raised."""
    return None if alarm else args.guard_keep


def refuse_stopped(args: argparse.Namespace, out: Path, alarm: dict[str, Any] | None) -> None:
    """Stop before training a run with an alarm under ``stop``, rather than train it a step past the alarm.

    Raises:
        SystemExit: ``out`` holds an alarm and ``--divergence-guard stop`` is given.
    """
    if alarm and args.divergence_guard == "stop":
        raise SystemExit(
            f"{out} holds an alarm of the divergence guard at step {alarm['step']} ({ALARM_FILE}); its checkpoints "
            "are kept. Start it again with --divergence-guard warn to train on, or use another --out-dir."
        )
