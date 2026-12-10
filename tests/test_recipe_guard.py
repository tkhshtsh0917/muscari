"""The divergence guard in the retrieval example: it does not change training, it records, it stops and keeps."""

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


def _weights(out):
    from safetensors.torch import load_file

    return {path.name: load_file(path) for path in sorted((out / "model").rglob("*.safetensors"))}


def test_watching_leaves_training_as_it_was_and_records_the_windows(example, tiny_model_dir, data, sae_dir, tmp_path):
    common = ("--sae", str(sae_dir), "--max-steps", "8", "--guard-window", "2")
    off = example.run(
        arguments(example, "sae", tiny_model_dir, data, tmp_path / "off", *common, "--divergence-guard", "off")
    )
    on = example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "on", *common))

    assert off["divergence_guard"] is None
    report = on["divergence_guard"]
    assert report["action"] == "warn" and report["start_step"] == 0 and report["window"] == 2
    assert [step for step, _ in report["windows"]] == [2, 4, 6, 8]
    logged = {entry["step"]: entry["base_loss"] for entry in on["train_log"]}
    assert report["windows"][0][1] == pytest.approx((logged[1] + logged[2]) / 2)

    first, second = _weights(tmp_path / "off"), _weights(tmp_path / "on")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name][key], second[name][key]) for name in first for key in first[name])
    assert json.loads((tmp_path / "on" / "results.json").read_text(encoding="utf-8"))["divergence_guard"] == report


def test_stop_ends_training_at_the_alarm_and_keeps_the_earlier_checkpoints(
    example, tiny_model_dir, data, sae_dir, tmp_path, monkeypatch
):
    # A tiny encoder does not diverge on cue: the alarm is raised at step 6 by hand.
    original = DivergenceGuard.observe

    def observe(self, step, value):
        raised = original(self, step, value)
        if step == 6 and self.alarm is None:
            self.alarm = {"step": step, "value": value, "best": value}
            return True
        return raised

    monkeypatch.setattr(DivergenceGuard, "observe", observe)
    args = arguments(
        example,
        "sae",
        tiny_model_dir,
        data,
        tmp_path / "out",
        "--sae",
        str(sae_dir),
        "--max-steps",
        "20",
        "--guard-window",
        "1",
        "--divergence-guard",
        "stop",
        "--guard-keep",
        "3",
    )
    result = example.run(args)

    assert result["divergence_guard"]["alarm"]["step"] == 6
    assert max(entry["step"] for entry in result["train_log"]) == 6
    # Checkpoints every 2 steps (a tenth of 20), three kept before the alarm.
    kept = sorted(int(path.name.split("-")[1]) for path in (tmp_path / "out" / "checkpoints").iterdir())
    assert kept == [2, 4, 6]
