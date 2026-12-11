"""The guard in the retrieval example: training unchanged, the checkpoints kept, a stopped run started again."""

from __future__ import annotations

import json

import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, save_topk_sae
from muscari.training.guard import DivergenceGuard

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")
from support_recipe import arguments


@pytest.fixture
def sae_dir(tmp_path):
    torch.manual_seed(42)
    return save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})


@pytest.fixture
def alarm_at_six(monkeypatch):
    """A tiny encoder does not diverge on cue: the alarm is raised at step 6 by hand, also when a log is replayed."""
    original = DivergenceGuard.observe

    def observe(self, step, value):
        raised = original(self, step, value)
        if step == 6 and self.alarm is None:
            self.alarm = {"step": 6, "steps": 1, "value": value, "best": value, "reason": "ratio"}
            return True
        return raised

    monkeypatch.setattr(DivergenceGuard, "observe", observe)


def _weights(out):
    from safetensors.torch import load_file

    return {path.name: load_file(path) for path in sorted((out / "model").rglob("*.safetensors"))}


def _kept(out):
    return sorted(int(path.name.split("-")[1]) for path in (out / "checkpoints").glob("checkpoint-*"))


def _run(example, tiny_model_dir, data, sae_dir, out, *extra):
    # A ratio no tiny run reaches, so that the alarm comes only at step 6.
    common = ("--sae", str(sae_dir), "--max-steps", "20", "--guard-window", "1", "--guard-ratio", "1e6")
    return example.run(arguments(example, "sae", tiny_model_dir, data, out, *common, *extra))


def test_watching_leaves_training_as_it_was_and_records_the_windows(example, tiny_model_dir, data, sae_dir, tmp_path):
    # 40 steps: logged every 2 steps unwatched and every step watched, so the logging differs.
    common = ("--sae", str(sae_dir), "--max-steps", "40", "--guard-window", "1")
    off = example.run(
        arguments(example, "sae", tiny_model_dir, data, tmp_path / "off", *common, "--divergence-guard", "off")
    )
    on = example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "on", *common))

    assert off["divergence_guard"] is None
    assert [entry["step"] for entry in off["train_log"]] == list(range(2, 41, 2))
    report = on["divergence_guard"]
    assert report["action"] == "warn" and report["start_step"] == 2 and report["window"] == 1
    assert [step for step, _ in report["windows"]] == list(range(1, 41))
    assert [value for _, value in report["windows"]] == [entry["base_loss"] for entry in on["train_log"]]

    first, second = _weights(tmp_path / "off"), _weights(tmp_path / "on")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name][key], second[name][key]) for name in first for key in first[name])
    assert json.loads((tmp_path / "on" / "results.json").read_text(encoding="utf-8"))["divergence_guard"] == report


def test_warn_keeps_every_checkpoint_from_the_alarm_on(example, tiny_model_dir, data, sae_dir, tmp_path, alarm_at_six):
    result = _run(example, tiny_model_dir, data, sae_dir, tmp_path / "out")

    assert result["divergence_guard"]["alarm"]["step"] == 6
    assert max(entry["step"] for entry in result["train_log"]) == 20
    # Checkpoints every 2 steps (a tenth of 20); one kept until the alarm, none deleted after it.
    assert _kept(tmp_path / "out") == [4, 6, 8, 10, 12, 14, 16, 18, 20]


def test_a_stopped_run_stays_stopped_and_continues_with_warn(
    example, tiny_model_dir, data, sae_dir, tmp_path, alarm_at_six
):
    out = tmp_path / "out"
    stopped = _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")
    assert max(entry["step"] for entry in stopped["train_log"]) == 6
    assert _kept(out) == [4, 6]

    with pytest.raises(SystemExit, match="stopped by the divergence guard at step 6"):
        _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "stop")
    assert _kept(out) == [4, 6]

    # The guard's options may change on a second start; the earlier alarm still keeps every checkpoint.
    continued = _run(example, tiny_model_dir, data, sae_dir, out, "--divergence-guard", "off")
    assert continued["resumed"] and max(entry["step"] for entry in continued["train_log"]) == 20
    assert _kept(out) == [4, 6, 8, 10, 12, 14, 16, 18, 20]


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
def test_guard_options_out_of_range_are_refused_when_read(example, tiny_model_dir, data, tmp_path, option):
    with pytest.raises(SystemExit):
        arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *option)
    assert not (tmp_path / "out").exists()


def test_a_teacher_without_the_contrastive_loss_leaves_nothing_to_watch(example, tiny_model_dir, data, tmp_path):
    from train_retriever.guard import build_guard, logging_steps

    extra = ("--max-steps", "400", "--guard-window", "5", "--distill-weight", "1", "--contrastive-weight", "0")
    args = arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *extra)
    with pytest.warns(UserWarning, match="no contrastive loss to watch"):
        assert build_guard(args) is None
    assert logging_steps(args) == 20  # a twentieth of the run, not one window

    args.contrastive_weight = 0.5
    assert build_guard(args) is not None and logging_steps(args) == 5
