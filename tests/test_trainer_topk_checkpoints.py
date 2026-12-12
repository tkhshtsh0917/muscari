"""The Top-K trainer: checkpoints, resuming, logs and configuration checks."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from support_trainer_topk import small_config, sparse_dictionary_batches

from muscari import TopKTrainer
from muscari.sae.trainers import CHECKPOINT_NAME


def test_resuming_from_a_checkpoint_continues_exactly(tmp_path: Path) -> None:
    cfg = small_config()
    batches = sparse_dictionary_batches(cfg.total_steps)

    uninterrupted = TopKTrainer(cfg, d_in=16)
    uninterrupted.fit(batches)

    first_half = TopKTrainer(cfg, d_in=16)
    first_half.fit(batches[:20])
    first_half.save_checkpoint(tmp_path / CHECKPOINT_NAME, data={"texts_seen": 123})

    resumed = TopKTrainer(small_config(seed=99), d_in=16)  # a different initialisation
    data_state = resumed.load_checkpoint(tmp_path / CHECKPOINT_NAME)
    resumed.fit(batches[20:])

    assert data_state == {"texts_seen": 123}
    assert (resumed.step, resumed.tokens_seen) == (uninterrupted.step, uninterrupted.tokens_seen)
    assert torch.equal(resumed.tokens_since_fired, uninterrupted.tokens_since_fired)
    for restored, reference in zip(resumed.sae.parameters(), uninterrupted.sae.parameters(), strict=True):
        assert torch.equal(restored, reference)


def test_fit_writes_logs_config_and_periodic_checkpoints(tmp_path: Path) -> None:
    cfg = small_config(checkpoint_every=15)
    trainer = TopKTrainer(cfg, d_in=16)
    seen: list[dict[str, Any]] = []

    trainer.fit(
        sparse_dictionary_batches(cfg.total_steps + 5),  # extra batches are left unused
        out_dir=tmp_path,
        log_fn=seen.append,
        data_state=lambda: {"texts_seen": trainer.step * 7},
    )

    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert [record["step"] for record in log] == [10, 20, 30, 40]
    assert log == seen
    assert log[-1]["tokens"] == cfg.total_tokens and log[-1]["tokens_per_sec"] > 0
    assert json.loads((tmp_path / "trainer_config.json").read_text())["num_latents"] == 64

    checkpoint = torch.load(tmp_path / CHECKPOINT_NAME, weights_only=True)
    assert checkpoint["step"] == 40 and checkpoint["data"] == {"texts_seen": 280}  # 15, 30 and the end
    assert not (tmp_path / (CHECKPOINT_NAME + ".tmp")).exists()


def test_a_completed_run_does_not_consume_batches() -> None:
    trainer = TopKTrainer(small_config(), d_in=16)
    trainer.fit(sparse_dictionary_batches(40))

    def fail() -> Iterator[torch.Tensor]:
        raise AssertionError("no batch should be requested")
        yield

    trainer.fit(fail())

    assert trainer.step == 40


def test_fit_stops_early_when_the_batches_run_out() -> None:
    trainer = TopKTrainer(small_config(), d_in=16)
    trainer.fit(sparse_dictionary_batches(7))

    assert trainer.step == 7


@pytest.mark.parametrize(
    ("overrides", "d_in"),
    [({"num_latents": 128}, 16), ({"k": 3}, 16), ({"batch_tokens": 128}, 16), ({}, 8)],
)
def test_a_checkpoint_from_a_different_shape_is_refused(tmp_path: Path, overrides: dict[str, int], d_in: int) -> None:
    TopKTrainer(small_config(), d_in=16).save_checkpoint(tmp_path / CHECKPOINT_NAME)

    with pytest.raises(ValueError, match="does not match"):
        TopKTrainer(small_config(**overrides), d_in=d_in).load_checkpoint(tmp_path / CHECKPOINT_NAME)


def test_training_length_may_be_extended_on_resume(tmp_path: Path) -> None:
    TopKTrainer(small_config(), d_in=16).save_checkpoint(tmp_path / CHECKPOINT_NAME)

    TopKTrainer(small_config(total_tokens=256 * 80), d_in=16).load_checkpoint(tmp_path / CHECKPOINT_NAME)


@pytest.mark.parametrize(
    "overrides",
    [
        {"k": 0},
        {"k": 65},
        {"aux_k": -1},
        {"batch_tokens": 0},
        {"total_tokens": 100},
        {"lr": 0.0},
        {"warmup_frac": 1.0},
        {"dead_after_tokens": 0},
        {"log_every": 0},
        {"checkpoint_every": -1},
    ],
)
def test_invalid_configurations_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        small_config(**overrides)
