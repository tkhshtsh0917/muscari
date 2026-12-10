"""The divergence guard of a recipe run: its options, the logging and checkpoints it needs, and the callback."""

from __future__ import annotations

import argparse

from muscari.training.guard import ACTIONS, DivergenceGuard


def add_guard_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("divergence guard")
    group.add_argument(
        "--divergence-guard",
        choices=("off", *ACTIONS),
        default="warn",
        help="watch the contrastive loss in windows and warn (default) or stop when it jumps; off: not watched",
    )
    group.add_argument("--guard-window", type=int, default=100, help="steps per window of the guard")
    group.add_argument(
        "--guard-ratio",
        type=float,
        default=2.0,
        help="alarm when a window's mean is this many times the lowest earlier one",
    )
    group.add_argument(
        "--guard-min-gap",
        type=float,
        default=0.0,
        help="and at least this much above it",
    )
    group.add_argument(
        "--guard-keep",
        type=int,
        default=0,
        metavar="N",
        help="keep the last N checkpoints instead of one; after an alarm none is deleted",
    )


def logging_steps(args: argparse.Namespace) -> int:
    """A log line every twentieth of the run, and at least once per window when the guard watches."""
    steps = max(1, args.max_steps // 20)
    return steps if args.divergence_guard == "off" else min(steps, args.guard_window)


def checkpoints_kept(args: argparse.Namespace) -> int:
    return max(1, args.guard_keep)


def build_guard(args: argparse.Namespace) -> DivergenceGuard | None:
    """The callback, watching from the end of the learning-rate warmup; None with ``off``."""
    if args.divergence_guard == "off":
        return None
    return DivergenceGuard(
        window=args.guard_window,
        ratio=args.guard_ratio,
        min_gap=args.guard_min_gap,
        start_step=int(args.max_steps * args.warmup_ratio),
        action=args.divergence_guard,
    )
