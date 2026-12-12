"""Normalised token scores: their bounds, their relation to the logit shift, and the head that uses them."""

from __future__ import annotations

import math
from pathlib import Path

import apis
import pytest
import torch
from tiny import make_rows, module_at

pytest.importorskip("sentence_transformers")


from muscari.heads import (  # noqa: E402
    VocabularyPooling,
    build_vocabulary_encoder,
    estimate_energy_center,
    token_energy,
    token_scores,
)

TEXTS = [row["pos"] for row in make_rows(6)]


def _logits(tokens: int = 7, vocabulary: int = 40) -> torch.Tensor:
    return torch.randn(tokens, vocabulary, generator=torch.Generator().manual_seed(0)) * 4


def test_without_a_threshold_the_scores_are_shifted_logits() -> None:
    logits = _logits()

    assert torch.equal(token_scores(logits, shift=1.5), logits - 1.5)


@pytest.mark.parametrize("threshold", [0.5, 0.1, 0.01])
def test_a_probability_threshold_bounds_the_count_and_the_size(threshold: float) -> None:
    scores = token_scores(_logits(), probability_threshold=threshold)

    kept = (scores > 0).sum(dim=1)
    assert (kept < 1 / threshold).all()
    assert scores.max() <= -math.log(threshold)
    # Positive exactly where the probability exceeds the threshold.
    assert torch.equal(scores > 0, torch.softmax(_logits(), dim=1) > threshold)


def test_the_scores_do_not_change_when_a_token_gains_a_constant() -> None:
    logits = _logits()
    moved = logits + torch.arange(logits.shape[0]).unsqueeze(1) * 3.0

    assert torch.allclose(
        token_scores(moved, probability_threshold=0.05),
        token_scores(logits, probability_threshold=0.05),
        atol=1e-5,
    )


def test_full_energy_gives_back_a_logit_shift() -> None:
    logits = _logits()
    threshold, center = 0.02, 1.25

    scores = token_scores(logits, probability_threshold=threshold, energy=1.0, energy_center=center)

    assert torch.allclose(scores, logits - (center + math.log(threshold)), atol=1e-5)


def test_the_temperature_divides_the_logits_first() -> None:
    logits = _logits()

    assert torch.allclose(
        token_scores(logits, probability_threshold=0.05, temperature=2.0),
        token_scores(logits / 2.0, probability_threshold=0.05),
        atol=1e-6,
    )
    assert torch.allclose(token_energy(logits, 2.0), torch.logsumexp(logits / 2.0, dim=1))


def test_the_head_pools_bounded_sparse_vectors(tiny_mlm_dir: Path) -> None:
    threshold = 0.05
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=threshold,
        saturation="none",
        max_seq_length=32,
        device="cpu",
    )

    vectors = model.encode_document(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False)

    assert (vectors == 0).any() and (vectors > 0).any()
    assert vectors.max() <= -math.log(threshold) + 1e-5


def test_the_head_trains_through_the_normalisation(tiny_mlm_dir: Path) -> None:
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        temperature=2.0,
        max_seq_length=32,
        device="cpu",
    )
    features = model.tokenize(TEXTS[:2])

    model(features)["sentence_embedding"].sum().backward()

    gradients = [p.grad for p in model[0].parameters() if p.grad is not None]
    assert gradients and any(g.abs().sum() > 0 for g in gradients)


def test_the_centre_is_estimated_and_saved(tiny_mlm_dir: Path, tmp_path: Path) -> None:
    evaluation = apis.retrieval_evaluation()

    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.05,
        energy=0.5,
        energy_center="auto",
        shift_texts=TEXTS,
        max_seq_length=32,
        device="cpu",
    )
    head = module_at(model, -1, VocabularyPooling)

    assert head.energy_center == pytest.approx(estimate_energy_center(model, TEXTS))
    model.save(str(tmp_path / "model"))
    args = evaluation.build_parser().parse_args(
        ["--model", str(tmp_path / "model"), "--device", "cpu", "--out", str(tmp_path / "eval.json")]
    )
    loaded = evaluation.load_model(args)[-1]

    assert isinstance(loaded, VocabularyPooling)
    assert loaded.get_config_dict() == head.get_config_dict()
    assert loaded.energy_center == head.energy_center


def test_invalid_settings_are_rejected(tiny_mlm_dir: Path) -> None:
    with pytest.raises(ValueError, match="probability_threshold"):
        VocabularyPooling(10, probability_threshold=1.0)
    with pytest.raises(ValueError, match="not both"):
        VocabularyPooling(10, shift=2.0, probability_threshold=0.1)
    with pytest.raises(ValueError, match="temperature"):
        VocabularyPooling(10, temperature=0.0)
    with pytest.raises(ValueError, match="shift_texts"):
        build_vocabulary_encoder(str(tiny_mlm_dir), probability_threshold=0.1, energy_center="auto")
