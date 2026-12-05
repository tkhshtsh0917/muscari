"""Capacity in the vocabulary head: training only, saved with the head, off by default."""

from __future__ import annotations

import pytest
import torch
from tiny import make_rows

pytest.importorskip("sentence_transformers")
from muscari.heads import VocabularyPooling, build_vocabulary_encoder  # noqa: E402

TEXTS = [row["pos"] for row in make_rows(8)]


def test_the_head_subtracts_the_bias_and_learns_it_only_in_training(tiny_mlm_dir):
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturation="none",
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
        saturation="none",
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
        saturation="none",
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


@pytest.mark.parametrize("shift", [5.0, "auto"])
def test_a_shift_is_refused_on_a_head_with_a_probability_threshold(tiny_mlm_dir, shift, monkeypatch):
    """The head refuses the pair when it is built from its saved settings, so building must refuse it too.

    It is refused before the encoder is loaded, which for a real model takes minutes.
    """
    from muscari.heads.vocabulary import build

    def no_loading(*args: object, **kwargs: object) -> None:
        raise AssertionError("the encoder was loaded before the settings were checked")

    monkeypatch.setattr(build, "Transformer", no_loading)
    with pytest.raises(ValueError, match="either a shift or a probability_threshold"):
        build_vocabulary_encoder(
            str(tiny_mlm_dir), shift=shift, shift_texts=TEXTS, probability_threshold=0.01, device="cpu"
        )


def test_auto_without_texts_is_refused_before_loading(tiny_mlm_dir, monkeypatch):
    from muscari.heads.vocabulary import build

    def no_loading(*args: object, **kwargs: object) -> None:
        raise AssertionError("the encoder was loaded before the settings were checked")

    monkeypatch.setattr(build, "Transformer", no_loading)
    with pytest.raises(ValueError, match="need shift_texts"):
        build_vocabulary_encoder(str(tiny_mlm_dir), shift="auto", device="cpu")
