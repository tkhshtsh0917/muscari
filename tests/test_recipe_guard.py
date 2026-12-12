"""The guard in the retrieval example: training unchanged, the checkpoints kept, a stopped run started again."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, save_topk_sae
from muscari.training.guard import DivergenceGuard

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import arguments


@pytest.fixture
def sae_dir(tmp_path: Path) -> Path:
    torch.manual_seed(42)
    return save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})


@pytest.fixture
def alarm_at_five(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny encoder does not diverge on cue: the alarm is raised at step 5, not a step that saves, by hand."""
    original = DivergenceGuard.observe

    def observe(self: DivergenceGuard, step: int, value: float) -> bool:
        raised = original(self, step, value)
        if step == 5 and self.alarm is None:
            self.alarm = {"step": 5, "steps": 1, "value": value, "best": value, "reason": "ratio"}
            return True
        return raised

    monkeypatch.setattr(DivergenceGuard, "observe", observe)


def _weights(out: Path) -> dict[str, dict[str, torch.Tensor]]:
    from safetensors.torch import load_file

    return {path.name: load_file(path) for path in sorted((out / "model").rglob("*.safetensors"))}


def _kept(out: Path) -> list[int]:
    return sorted(int(path.name.split("-")[1]) for path in (out / "checkpoints").glob("checkpoint-*"))


def _run(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], sae_dir: Path, out: Path, *extra: str
) -> dict[str, Any]:
    # A ratio no tiny run reaches, so that the alarm comes only at step 5.
    common = ("--sae", str(sae_dir), "--max-steps", "20", "--guard-window", "1", "--guard-ratio", "1e6")
    return example.run(arguments(example, "sae", tiny_model_dir, data, out, *common, *extra))


def test_watching_leaves_training_as_it_was_and_records_the_windows(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], sae_dir: Path, tmp_path: Path
) -> None:
    # 40 steps: logged every 2 steps unwatched and every step watched, so the logging differs.
    common = ("--sae", str(sae_dir), "--max-steps", "40", "--guard-window", "1")
    off = example.run(
        arguments(example, "sae", tiny_model_dir, data, tmp_path / "off", *common, "--divergence-guard", "off")
    )
    on = example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "on", *common))

    assert off["divergence_guard"] is None and off["divergence_alarm"] is None and on["divergence_alarm"] is None
    assert [entry["step"] for entry in off["train_log"]] == list(range(2, 41, 2))
    report = on["divergence_guard"]
    assert report["action"] == "warn" and report["start_step"] == 2 and report["window"] == 1
    assert [step for step, _ in report["windows"]] == list(range(1, 41))
    assert [value for _, value in report["windows"]] == [entry["base_loss"] for entry in on["train_log"]]

    first, second = _weights(tmp_path / "off"), _weights(tmp_path / "on")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name][key], second[name][key]) for name in first for key in first[name])
    assert json.loads((tmp_path / "on" / "results.json").read_text(encoding="utf-8"))["divergence_guard"] == report


def test_warn_keeps_every_checkpoint_from_the_alarm_on(
    example: ModuleType,
    tiny_model_dir: Path,
    data: tuple[Path, Path],
    sae_dir: Path,
    tmp_path: Path,
    alarm_at_five: None,
) -> None:
    result = _run(example, tiny_model_dir, data, sae_dir, tmp_path / "out")

    assert result["divergence_guard"]["alarm"]["step"] == 5
    assert result["divergence_alarm"]["step"] == 5
    assert max(entry["step"] for entry in result["train_log"]) == 20
    # Checkpoints every 2 steps (a tenth of 20) and at the alarm; one kept until the alarm, none deleted after it.
    assert _kept(tmp_path / "out") == [4, 5, 6, 8, 10, 12, 14, 16, 18, 20]
    recorded = json.loads((tmp_path / "out" / "divergence-alarm.json").read_text(encoding="utf-8"))
    assert recorded["step"] == 5 and recorded["action"] == "warn"


@pytest.mark.parametrize("then", [("--divergence-guard", "off"), ()], ids=["off", "default"])
def test_a_stopped_run_stays_stopped_and_continues_under_other_guard_options(
    example: ModuleType,
    tiny_model_dir: Path,
    data: tuple[Path, Path],
    sae_dir: Path,
    tmp_path: Path,
    alarm_at_five: None,
    then: tuple[str, ...],
) -> None:
    out = tmp_path / "out"
    stopped = _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")
    assert max(entry["step"] for entry in stopped["train_log"]) == 5
    assert _kept(out) == [4, 5]

    with pytest.raises(SystemExit, match="alarm of the divergence guard at step 5"):
        _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")
    assert _kept(out) == [4, 5]

    # The guard's options may change on a second start; the recorded alarm still keeps every checkpoint.
    other = (*then, "--guard-ratio", "3", "--guard-window", "2", "--guard-keep", "2")
    continued = _run(example, tiny_model_dir, data, sae_dir, out, *other)
    assert continued["resumed"] and max(entry["step"] for entry in continued["train_log"]) == 20
    assert _kept(out) == [4, 5, 6, 8, 10, 12, 14, 16, 18, 20]

    assert continued["divergence_alarm"]["step"] == 5


def test_results_keep_the_recorded_alarm_when_the_guard_does_not_raise_it_again(
    example: ModuleType,
    tiny_model_dir: Path,
    data: tuple[Path, Path],
    sae_dir: Path,
    tmp_path: Path,
    alarm_at_five: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out"
    _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")

    # On the second start nothing raises the alarm again: the guard's report has none, results.json still does.
    monkeypatch.undo()
    continued = _run(example, tiny_model_dir, data, sae_dir, out)

    assert continued["divergence_guard"]["alarm"] is None
    assert continued["divergence_alarm"]["step"] == 5 and continued["divergence_alarm"]["action"] == "stop"
    written = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert written["divergence_alarm"] == continued["divergence_alarm"]
    assert _kept(out) == [4, 5, 6, 8, 10, 12, 14, 16, 18, 20]


def test_an_alarm_found_in_the_log_is_recorded_again_and_warn_trains_on(
    example: ModuleType,
    tiny_model_dir: Path,
    data: tuple[Path, Path],
    sae_dir: Path,
    tmp_path: Path,
    alarm_at_five: None,
) -> None:
    out = tmp_path / "out"
    _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")
    recorded = out / "divergence-alarm.json"
    first = json.loads(recorded.read_text(encoding="utf-8"))
    recorded.unlink()

    # The default action: the alarm is rebuilt from the checkpoint's log and written again.
    continued = _run(example, tiny_model_dir, data, sae_dir, out)
    assert continued["divergence_guard"]["action"] == "warn" and continued["divergence_guard"]["alarm"]["step"] == 5
    assert json.loads(recorded.read_text(encoding="utf-8")) == {**first, "action": "warn"}
    assert max(entry["step"] for entry in continued["train_log"]) == 20
    assert _kept(out) == [4, 5, 6, 8, 10, 12, 14, 16, 18, 20]


def test_an_unreadable_alarm_file_is_refused_with_its_name(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], sae_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "divergence-alarm.json").write_text("{", encoding="utf-8")
    with pytest.raises(SystemExit, match="divergence-alarm.json cannot be read"):
        _run(example, tiny_model_dir, data, sae_dir, out)


def test_a_loss_that_is_not_finite_is_logged_and_written_as_null(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    from datasets import Dataset
    from train_retriever.run import _training_arguments, _write_json

    args = arguments(example, "vocab", tiny_model_dir, data, tmp_path / "out")
    rows = Dataset.from_dict({"anchor": ["q"], "positive": ["d"]})
    assert _training_arguments(args, rows, tmp_path, None).logging_nan_inf_filter is False
    args.divergence_guard = "off"
    assert _training_arguments(args, rows, tmp_path, None).logging_nan_inf_filter is True

    _write_json(tmp_path / "r.json", {"train_log": [{"loss": float("nan")}], "alarm": {"value": float("inf")}})
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8")) == {
        "train_log": [{"loss": None}],
        "alarm": {"value": None},
    }


@pytest.mark.parametrize(
    "option",
    [
        ("--guard-window", "0"),
        ("--guard-ratio", "1"),
        ("--guard-ratio", "nan"),
        ("--guard-min-gap", "-0.1"),
        ("--guard-keep", "0"),
    ],
)
def test_guard_options_out_of_range_are_refused_when_read(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path, option: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit):
        arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *option)
    assert not (tmp_path / "out").exists()


def test_a_teacher_without_the_contrastive_loss_leaves_nothing_to_watch(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    from train_retriever.guard import build_guard, logging_steps

    extra = ("--max-steps", "400", "--guard-window", "5", "--distill-weight", "1", "--contrastive-weight", "0")
    args = arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *extra)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # not asked for: off without a word, as in the published recipes
        assert build_guard(args, tmp_path) is None
    assert logging_steps(args) == 20  # a twentieth of the run, not one window

    args.divergence_guard = "warn"
    with pytest.warns(UserWarning, match="no contrastive loss to watch"):
        assert build_guard(args, tmp_path) is None

    args.contrastive_weight = 0.5
    assert build_guard(args, tmp_path) is not None and logging_steps(args) == 5
