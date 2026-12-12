"""The divergence guard on its own: its windows and rule, what it does to a trainer, and a resumed run."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import TrainerControl

from muscari.training.guard import DivergenceGuard


def fed(guard: DivergenceGuard, values: list[float], every: int = 100) -> list[int]:
    """Feed one logged value per ``every`` steps; the steps at which the alarm was raised."""
    return [every * (i + 1) for i, value in enumerate(values) if guard.observe(every * (i + 1), value)]


def logged(
    guard: DivergenceGuard,
    step: int,
    value: float,
    limit: int | None = 3,
) -> tuple[SimpleNamespace, TrainerControl]:
    """Pass one training log through ``on_log``; the trainer's arguments and control afterwards."""
    args, control = SimpleNamespace(save_total_limit=limit), TrainerControl()
    guard.on_log(args, SimpleNamespace(global_step=step), control, logs={"loss": value, "base_loss": value})
    return args, control


def test_the_alarm_needs_both_the_ratio_and_the_gap_and_is_raised_once() -> None:
    assert fed(DivergenceGuard(), [0.3, 0.25, 0.49, 0.50, 1.2]) == [400]
    assert fed(DivergenceGuard(min_gap=0.3), [0.3, 0.25, 0.50, 0.55, 1.2]) == [400]  # 0.55 - 0.25 >= 0.3
    assert fed(DivergenceGuard(min_gap=0.3), [0.3, 0.25, 0.50, 0.54]) == []

    guard = DivergenceGuard()
    assert fed(guard, [0.2, 0.1, 0.19, 0.3, 0.9]) == [400]
    assert guard.alarm == {"step": 400, "steps": 100, "value": 0.3, "best": 0.1, "reason": "ratio"}


def test_a_window_of_zero_or_below_neither_alarms_nor_disarms_the_guard() -> None:
    assert fed(DivergenceGuard(), [0.0, 0.0, 0.4]) == []
    assert fed(DivergenceGuard(), [-0.5, -0.2, 0.3]) == []
    # A trainer that replaces a loss that is not finite logs 0; a later jump is still seen.
    assert fed(DivergenceGuard(), [0.3, 0.2, 0.0, 4.0]) == [400]


def test_a_loss_that_is_not_finite_raises_the_alarm_at_once() -> None:
    for value in (math.nan, math.inf):
        guard = DivergenceGuard(start_step=1000)
        assert fed(guard, [0.3, value]) == [200]
        assert guard.alarm is not None and guard.alarm["reason"] == "not finite"

    first = DivergenceGuard()
    assert fed(first, [math.nan, 0.1, 0.1, 5.0]) == [100]  # the first window, not a disarmed guard


def test_the_start_step_ends_the_windows_that_are_ignored() -> None:
    # 0.05 at step 100 would make 0.3 at 300 an alarm; it is before the start and ignored.
    assert fed(DivergenceGuard(start_step=200), [0.05, 0.2, 0.3, 0.35]) == []
    assert fed(DivergenceGuard(start_step=200), [0.05, 0.2, 0.3, 0.6]) == [400]
    # A window ending exactly at the start is before it.
    assert fed(DivergenceGuard(start_step=100), [0.05, 0.2, 0.39]) == []


def test_logged_values_are_pooled_into_windows_by_the_steps_they_cover() -> None:
    guard = DivergenceGuard(window=100)
    for step, value in ((50, 0.2), (100, 0.4), (130, 1.0), (200, 0.5), (200, 9.0), (170, 9.0)):
        guard.observe(step, value)
    # The repeated and the earlier step are ignored.
    assert guard.windows == [(100, pytest.approx(0.3)), (200, pytest.approx((30 * 1.0 + 70 * 0.5) / 100))]

    # A logging interval longer than the window gives windows of the logging interval.
    long = DivergenceGuard(window=100)
    assert fed(long, [0.3, 0.1, 0.25], every=550) == [1650]
    assert [step for step, _ in long.windows] == [550, 1100, 1650]
    assert long.alarm is not None and long.alarm["steps"] == 550


@pytest.mark.parametrize(("action", "stops"), [("warn", False), ("stop", True)])
def test_an_alarm_warns_or_stops_and_keeps_the_checkpoints(
    action: str, stops: bool, caplog: pytest.LogCaptureFixture
) -> None:
    guard = DivergenceGuard(window=200, action=action)
    for step, value in ((100, 0.2), (200, 0.2), (300, 0.15), (400, 0.15), (500, 0.2)):
        args, control = logged(guard, step, value)
        assert args.save_total_limit == 3 and not control.should_training_stop

    with caplog.at_level("WARNING"):
        args, control = logged(guard, 600, 0.45)
    assert args.save_total_limit is None and control.should_training_stop is stops and control.should_save
    assert "the 200 steps up to step 600" in caplog.text

    args, control = logged(guard, 800, 5.0)  # raised once
    assert args.save_total_limit == 3 and not control.should_training_stop


def test_a_log_without_the_watched_loss_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    guard = DivergenceGuard()
    args, control = SimpleNamespace(save_total_limit=1), TrainerControl()
    with caplog.at_level("WARNING"):
        for step in (100, 200):
            guard.on_log(args, SimpleNamespace(global_step=step), control, logs={"loss": 0.3})
        guard.on_log(args, SimpleNamespace(global_step=200), control, logs={"eval_loss": 0.3})
    assert caplog.text.count("has no base_loss") == 1 and guard.windows == []


def test_a_resumed_run_rebuilds_its_windows_from_the_log_history() -> None:
    history = [{"step": 100, "base_loss": 0.3, "loss": 0.3}, {"step": 200, "base_loss": 0.1}, {"step": 200, "eval": 1}]
    resumed = DivergenceGuard()
    resumed.on_train_begin(SimpleNamespace(save_total_limit=1), SimpleNamespace(log_history=history), TrainerControl())
    continuous = DivergenceGuard()
    fed(continuous, [0.3, 0.1])

    assert resumed.windows == continuous.windows
    assert resumed.observe(300, 0.2) and resumed.alarm is not None and resumed.alarm["best"] == 0.1


@pytest.mark.parametrize(("action", "stops"), [("warn", False), ("stop", True)])
def test_a_run_resumed_after_its_alarm_keeps_the_checkpoints_again(
    action: str, stops: bool, caplog: pytest.LogCaptureFixture
) -> None:
    history = [{"step": step, "base_loss": value} for step, value in ((100, 0.2), (200, 0.1), (300, 0.5))]
    guard = DivergenceGuard(action=action)
    args, control = SimpleNamespace(save_total_limit=1), TrainerControl()
    with caplog.at_level("WARNING"):
        guard.on_train_begin(args, SimpleNamespace(log_history=history), control)

    assert guard.alarm is not None and guard.alarm["step"] == 300
    assert args.save_total_limit is None and control.should_training_stop is stops
    assert "before this start" in caplog.text


def test_one_guard_used_for_two_runs_starts_the_second_afresh() -> None:
    guard = DivergenceGuard()
    fed(guard, [0.3, 0.1, 0.1])
    guard.on_train_begin(SimpleNamespace(save_total_limit=1), SimpleNamespace(log_history=[]), TrainerControl())
    assert guard.windows == [] and guard.alarm is None
    assert fed(guard, [0.5, 0.4, 0.3]) == []  # not compared with the first run's 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"ratio": 0.9},
        {"ratio": 1.0},
        {"ratio": math.nan},
        {"ratio": math.inf},
        {"min_gap": -0.1},
        {"min_gap": math.nan},
        {"start_step": -1},
        {"action": "restart"},
    ],
)
def test_settings_out_of_range_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        DivergenceGuard(**kwargs)


def test_the_report_holds_the_settings_the_windows_and_the_alarm() -> None:
    guard = DivergenceGuard(window=10, start_step=5, action="stop")
    fed(guard, [0.4, 0.2, 0.5], every=10)

    assert json.loads(json.dumps(guard.report())) == {
        "key": "base_loss",
        "window": 10,
        "ratio": 2.0,
        "min_gap": 0.0,
        "start_step": 5,
        "action": "stop",
        "alarm": {"step": 30, "steps": 10, "value": 0.5, "best": 0.2, "reason": "ratio"},
        "windows": [[10, 0.4], [20, 0.2], [30, 0.5]],
    }
