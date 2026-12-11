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


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _ratio(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 1):
        raise argparse.ArgumentTypeError(f"must be a finite number above 1, got {text}")
    return value


def _gap(text: str) -> float:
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
        default="warn",
        help="watch the contrastive loss in windows and warn (default) or stop when it jumps; off: not watched",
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


def watches(args: argparse.Namespace) -> bool:
    """Whether the guard has a loss to watch: off, or a teacher with no contrastive part, leaves none."""
    if args.divergence_guard == "off":
        return False

    return not (uses_teacher(args) and args.contrastive_weight == 0)


def logging_steps(args: argparse.Namespace) -> int:
    """A log line every twentieth of the run, and at least once per window when the guard watches."""
    steps = max(1, args.max_steps // 20)
    return min(steps, args.guard_window) if watches(args) else steps


def build_guard(args: argparse.Namespace) -> DivergenceGuard | None:
    """The callback, watching from the end of the learning-rate warmup; None when it has nothing to watch."""
    if args.divergence_guard != "off" and not watches(args):
        warnings.warn("--contrastive-weight 0 leaves no contrastive loss to watch; the guard is off.", stacklevel=2)
    if not watches(args):
        return None

    return DivergenceGuard(
        window=args.guard_window,
        ratio=args.guard_ratio,
        min_gap=args.guard_min_gap,
        start_step=int(args.max_steps * args.warmup_ratio),
        action=args.divergence_guard,
    )


def earlier_alarm(args: argparse.Namespace, out: Path) -> dict[str, Any] | None:
    """The alarm in the log of the last checkpoint in ``out``, judged with the guard's current settings.

    Read whatever ``--divergence-guard`` says, so that a run started again with the guard off still
    keeps the checkpoints from before an alarm.
    """
    checkpoints = sorted((out / "checkpoints").glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    state = checkpoints[-1] / "trainer_state.json" if checkpoints else None
    if state is None or not state.exists():
        return None

    guard = DivergenceGuard(
        window=args.guard_window,
        ratio=args.guard_ratio,
        min_gap=args.guard_min_gap,
        start_step=int(args.max_steps * args.warmup_ratio),
    )
    return guard.rebuild(json.loads(state.read_text(encoding="utf-8"))["log_history"])


def checkpoints_kept(args: argparse.Namespace, alarm: dict[str, Any] | None) -> int | None:
    """``--guard-keep`` checkpoints; all of them (None) once an alarm was raised."""
    return None if alarm else args.guard_keep


def refuse_stopped(args: argparse.Namespace, out: Path, alarm: dict[str, Any] | None) -> None:
    """Stop before training a run that ``stop`` already ended, rather than train it a step past the alarm.

    Raises:
        SystemExit: ``out`` holds an alarm and ``--divergence-guard stop`` is given.
    """
    if alarm and args.divergence_guard == "stop":
        raise SystemExit(
            f"{out} was stopped by the divergence guard at step {alarm['step']}. Its checkpoints are kept; "
            "start it again with --divergence-guard warn to train on, or use another --out-dir."
        )
