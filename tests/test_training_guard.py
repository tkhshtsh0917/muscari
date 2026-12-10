"""The divergence guard: its windows and rule, what it does to a trainer, and its place in the recipe."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")
from transformers import TrainerControl

from muscari.training.guard import DivergenceGuard


def fed(guard: DivergenceGuard, values: list[float], every: int = 100) -> list[int]:
    """Feed one logged value per ``every`` steps; the steps at which the alarm was raised."""
    return [every * (i + 1) for i, value in enumerate(values) if guard.observe(every * (i + 1), value)]


def test_the_alarm_needs_both_the_ratio_and_the_gap_and_is_raised_once():
    assert fed(DivergenceGuard(), [0.3, 0.25, 0.49, 0.50, 1.2]) == [400]
    assert fed(DivergenceGuard(min_gap=0.3), [0.3, 0.25, 0.50, 0.55, 1.2]) == [400]  # 0.55 - 0.25 >= 0.3
    assert fed(DivergenceGuard(min_gap=0.3), [0.3, 0.25, 0.50, 0.54]) == []
    guard = DivergenceGuard()
    assert fed(guard, [0.2, 0.1, 0.19, 0.3, 0.9]) == [400]
    assert guard.alarm == {"step": 400, "value": 0.3, "best": 0.1}


def test_a_loss_that_is_zero_or_negative_raises_nothing():
    assert fed(DivergenceGuard(), [0.0, 0.0, 0.4]) == []
    assert fed(DivergenceGuard(), [-0.5, -0.2, 0.3]) == []


def test_windows_before_the_start_neither_alarm_nor_set_the_lowest_mean():
    guard = DivergenceGuard(start_step=200)
    # 0.05 at step 100 would make 0.3 at 300 an alarm; it is before the start and ignored.
    assert fed(guard, [0.05, 0.2, 0.3, 0.35]) == []
    assert fed(DivergenceGuard(start_step=200), [0.05, 0.2, 0.3, 0.6]) == [400]


def test_logged_values_are_pooled_into_windows_by_the_steps_they_cover():
    guard = DivergenceGuard(window=100)
    for step, value in ((50, 0.2), (100, 0.4), (130, 1.0), (200, 0.5)):
        guard.observe(step, value)
    assert guard.windows == [(100, pytest.approx(0.3)), (200, pytest.approx((30 * 1.0 + 70 * 0.5) / 100))]
    # A logging interval longer than the window gives windows of the logging interval.
    long = DivergenceGuard(window=100)
    assert fed(long, [0.3, 0.1, 0.25], every=550) == [1650]
    assert [step for step, _ in long.windows] == [550, 1100, 1650]


def _callback_args(limit=3):
    return SimpleNamespace(save_total_limit=limit)


@pytest.mark.parametrize(("action", "stops"), [("warn", False), ("stop", True)])
def test_an_alarm_warns_or_stops_and_keeps_the_checkpoints(action, stops, caplog):
    guard = DivergenceGuard(action=action)
    args, control = _callback_args(), TrainerControl()
    for step, value in ((100, 0.2), (200, 0.15), (300, 0.2)):
        guard.on_log(args, SimpleNamespace(global_step=step), control, logs={"base_loss": value, "loss": value})
    assert args.save_total_limit == 3 and not control.should_training_stop

    with caplog.at_level("WARNING"):
        guard.on_log(args, SimpleNamespace(global_step=400), control, logs={"base_loss": 0.31})
    assert args.save_total_limit is None and control.should_training_stop is stops
    assert "step 400" in caplog.text
    guard.on_log(args, SimpleNamespace(global_step=500), control, logs={"loss": 9.0})  # no base_loss: ignored


def test_a_resumed_run_rebuilds_its_windows_from_the_log_history():
    history = [{"step": 100, "base_loss": 0.3, "loss": 0.3}, {"step": 200, "base_loss": 0.1}, {"step": 200, "eval": 1}]
    resumed = DivergenceGuard()
    resumed.on_train_begin(_callback_args(), SimpleNamespace(log_history=history), TrainerControl())
    continuous = DivergenceGuard()
    fed(continuous, [0.3, 0.1])
    assert resumed.windows == continuous.windows
    assert resumed.observe(300, 0.2) and resumed.alarm == {"step": 300, "value": 0.2, "best": 0.1}


@pytest.mark.parametrize(
    "kwargs",
    [{"window": 0}, {"ratio": 0.9}, {"min_gap": -0.1}, {"action": "restart"}],
)
def test_settings_out_of_range_are_refused(kwargs):
    with pytest.raises(ValueError):
        DivergenceGuard(**kwargs)


def test_the_report_holds_the_settings_the_windows_and_the_alarm():
    guard = DivergenceGuard(window=10, start_step=5, action="stop")
    fed(guard, [0.4, 0.2, 0.5], every=10)
    assert json.loads(json.dumps(guard.report())) == {
        "key": "base_loss",
        "window": 10,
        "ratio": 2.0,
        "min_gap": 0.0,
        "start_step": 5,
        "action": "stop",
        "alarm": {"step": 30, "value": 0.5, "best": 0.2},
        "windows": [[10, 0.4], [20, 0.2], [30, 0.5]],
    }
