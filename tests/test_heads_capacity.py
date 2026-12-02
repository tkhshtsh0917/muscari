"""The cap on the share of texts an entry appears in: its biases, and the head that uses them."""

from __future__ import annotations

import pytest
import torch
from tiny import make_rows

pytest.importorskip("sentence_transformers")

from muscari.heads import TermCapacity, VocabularyPooling, build_vocabulary_encoder  # noqa: E402

TEXTS = [row["pos"] for row in make_rows(8)]


def _pooled(texts: int = 20, size: int = 6) -> torch.Tensor:
    """Entry 0 in every text, entry 1 in a tenth of them, the rest in none."""
    pooled = torch.zeros(texts, size)
    pooled[:, 0] = 1.0
    pooled[: texts // 10, 1] = 1.0
    return pooled


def test_only_an_entry_over_its_capacity_gets_a_bias():
    capacity = TermCapacity(6, capacity=0.2, window=100)

    for _ in range(20):
        capacity.observe(_pooled())

    assert capacity.share[0] > 0.9 and capacity.share[1] < 0.2
    assert capacity.bias[0] > 0
    assert torch.equal(capacity.bias[1:], torch.zeros(5))


def test_a_bias_returns_to_zero_when_the_entry_is_gone():
    capacity = TermCapacity(6, capacity=0.2, window=100)
    for _ in range(20):
        capacity.observe(_pooled())
    grown = capacity.bias[0].item()

    for _ in range(200):
        capacity.observe(torch.zeros(20, 6))

    assert grown > 0 and capacity.bias[0] == 0


def test_the_loop_holds_an_entry_near_its_capacity():
    # Entry 0 is carried by a text whenever its score, 3 minus the bias, beats that text's noise.
    generator = torch.Generator().manual_seed(0)
    capacity = TermCapacity(4, capacity=0.1, rate=0.25, window=500)
    shares = []

    for _ in range(600):
        noise = torch.randn(50, generator=generator)
        pooled = torch.zeros(50, 4)
        pooled[:, 0] = torch.relu(3.0 - capacity.bias[0] + noise)
        capacity.observe(pooled)
        shares.append((pooled[:, 0] > 0).float().mean().item())

    assert sum(shares[:20]) / 20 > 0.9
    assert sum(shares[-200:]) / 200 == pytest.approx(0.1, abs=0.05)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="capacity"):
        TermCapacity(4, capacity=1.0)
    with pytest.raises(ValueError, match="positive"):
        TermCapacity(4, capacity=0.1, rate=0.0)


def test_the_head_subtracts_the_bias_and_learns_it_only_in_training(tiny_mlm_dir):
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturate=False,
        capacity=0.05,
        capacity_window=200,
        max_seq_length=32,
        device="cpu",
    )
    head = model[-1]
    features = model.tokenize(TEXTS)

    model.eval()
    before = model(dict(features))["sentence_embedding"]
    assert head.term_capacity.share.sum() == 0

    model.train()
    for _ in range(40):
        model(dict(features))
    model.eval()
    after = model(dict(features))["sentence_embedding"]

    frequent = (before > 0).float().mean(dim=0) > 0.5
    assert frequent.any() and (head.term_capacity.bias[frequent] > 0).all()
    assert (after[:, frequent] < before[:, frequent]).any()
    untouched = head.term_capacity.bias == 0
    assert torch.equal(after[:, untouched], before[:, untouched])


def test_passes_without_gradients_are_not_counted(tiny_mlm_dir):
    # GradCache encodes every mini-batch once without gradients and once with them.
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturate=False,
        capacity=0.05,
        max_seq_length=32,
        device="cpu",
    )
    head = model[-1]
    features = model.tokenize(TEXTS)
    model.train()

    with torch.no_grad():
        model(dict(features))
    assert head.term_capacity.share.sum() == 0

    model(dict(features))
    assert head.term_capacity.share.sum() > 0


def test_the_biases_are_saved_with_the_head(tiny_mlm_dir, tmp_path):
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturate=False,
        capacity=0.05,
        capacity_window=50,
        max_seq_length=32,
        device="cpu",
    )
    head = model[-1]
    model.train()
    for _ in range(10):
        model(model.tokenize(TEXTS))

    head.save(str(tmp_path))
    loaded = VocabularyPooling.load(str(tmp_path))

    assert head.term_capacity.bias.sum() > 0
    assert torch.equal(loaded.term_capacity.bias, head.term_capacity.bias)
    assert torch.equal(loaded.term_capacity.share, head.term_capacity.share)
    assert loaded.get_config_dict() == head.get_config_dict()


def test_without_a_capacity_nothing_is_tracked(tiny_mlm_dir):
    model = build_vocabulary_encoder(str(tiny_mlm_dir), probability_threshold=0.01, max_seq_length=32, device="cpu")

    model.train()
    model(model.tokenize(TEXTS))

    assert model[-1].term_capacity is None
