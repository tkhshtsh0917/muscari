"""The Top-K trainer: schedule, learning, dead latents and the auxiliary loss."""

from __future__ import annotations

import math

import pytest
import torch
from support_trainer_topk import small_config, sparse_dictionary_batches

from muscari import TopKTrainer
from muscari.sae.trainers import warmup_cosine


def test_schedule_warms_up_linearly_then_decays_to_zero() -> None:
    multipliers = [warmup_cosine(step, total_steps=100, warmup_steps=5) for step in range(100)]

    assert multipliers[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert multipliers[5] == pytest.approx(1.0)
    assert all(earlier >= later for earlier, later in zip(multipliers[5:], multipliers[6:], strict=False))
    assert multipliers[52] == pytest.approx(0.5 * (1 + math.cos(math.pi * 47 / 95)))
    assert warmup_cosine(100, total_steps=100, warmup_steps=5) == pytest.approx(0.0)
    assert warmup_cosine(0, total_steps=100, warmup_steps=0) == pytest.approx(1.0)


def test_training_recovers_structure_in_sparse_data() -> None:
    cfg = small_config(total_tokens=256 * 1000, lr=3e-3)
    trainer = TopKTrainer(cfg, d_in=16)
    held_out = sparse_dictionary_batches(1, seed=1)[0]

    def fvu() -> float:
        with torch.no_grad():
            residual = (held_out - trainer.sae(held_out)).pow(2).sum()
            return (residual / (held_out - held_out.mean(dim=0)).pow(2).sum()).item()

    trainer.sae.init_b_dec(held_out)
    before = fvu()
    trainer.fit(sparse_dictionary_batches(1000))

    assert trainer.step == cfg.total_steps == 1000
    assert trainer.tokens_seen == 256 * 1000
    assert fvu() < 0.15 < 0.5 * before
    assert torch.allclose(trainer.sae.decoder.norm(dim=-1), torch.ones(64), atol=1e-5)


def test_learning_rate_follows_the_schedule() -> None:
    cfg = small_config(lr=1e-3, warmup_frac=0.1)
    trainer = TopKTrainer(cfg, d_in=16)
    rates = [trainer.train_step(batch)["lr"] for batch in sparse_dictionary_batches(cfg.total_steps)]

    assert rates[:4] == pytest.approx([0.25e-3, 0.5e-3, 0.75e-3, 1e-3])
    assert rates[-1] < 1e-5
    assert trainer.optimizer.param_groups[0]["lr"] == rates[-1]


def test_latents_die_after_the_token_window() -> None:
    cfg = small_config(num_latents=512, dead_after_tokens=300, aux_k=0)
    trainer = TopKTrainer(cfg, d_in=16)
    batches = sparse_dictionary_batches(3)

    trainer.train_step(batches[0])
    assert set(trainer.tokens_since_fired.tolist()) == {0, 256}
    assert not trainer.dead_mask().any()  # nothing has been silent for more than 300 tokens

    metrics = trainer.train_step(batches[1])
    silent = trainer.tokens_since_fired == 512
    assert silent.any()
    assert torch.equal(trainer.dead_mask(), silent)
    assert metrics["dead_frac"] == 0.0  # reported for the dictionary before the step

    assert trainer.train_step(batches[2])["dead_frac"] == pytest.approx(silent.float().mean().item())


def test_unused_fraction_counts_latents_silent_over_the_window() -> None:
    cfg = small_config(num_latents=512, aux_k=0)
    trainer = TopKTrainer(cfg, d_in=16)
    batches = sparse_dictionary_batches(2)

    assert trainer.unused_frac() == 0.0  # nothing has been trained yet

    trainer.train_step(batches[0])
    trainer.train_step(batches[1])
    silent_for_both = (trainer.tokens_since_fired == 512).float().mean().item()
    silent_for_last = (trainer.tokens_since_fired >= 256).float().mean().item()

    assert 0 < silent_for_both < silent_for_last
    assert trainer.unused_frac() == pytest.approx(silent_for_both)  # the window is the whole run so far
    assert trainer.unused_frac(window_tokens=256) == pytest.approx(silent_for_last)
    assert trainer.step_seconds > 0


def test_a_selected_latent_with_zero_activation_does_not_count_as_firing() -> None:
    cfg = small_config(num_latents=4, k=4, aux_k=0)
    trainer = TopKTrainer(cfg, d_in=16)
    with torch.no_grad():
        trainer.sae.encoder.bias[0] = -1e6  # always selected because k == num_latents, never positive

    trainer.train_step(sparse_dictionary_batches(1)[0])

    assert trainer.tokens_since_fired[0] == 256
    assert (trainer.tokens_since_fired[1:] == 0).any()


def test_auxiliary_loss_is_active_once_latents_are_dead() -> None:
    cfg = small_config(dead_after_tokens=256, total_tokens=256 * 10)
    trainer = TopKTrainer(cfg, d_in=16)
    metrics = [trainer.train_step(batch) for batch in sparse_dictionary_batches(10)]

    assert metrics[0]["aux"] == 0.0
    assert any(record["dead_frac"] > 0 and record["aux"] > 0 for record in metrics)
