"""Capacity in the vocabulary head: training only, saved with the head, off by default."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tiny import make_rows, module_at

pytest.importorskip("sentence_transformers")

from muscari.heads import TermCapacity, VocabularyPooling, build_vocabulary_encoder  # noqa: E402

TEXTS = [row["pos"] for row in make_rows(8)]


def capacity_of(head: VocabularyPooling) -> TermCapacity:
    """The term capacity of ``head``; the test fails if the head has none."""
    assert head.term_capacity is not None
    return head.term_capacity


def test_the_head_subtracts_the_bias_and_learns_it_only_in_training(tiny_mlm_dir: Path) -> None:
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturation="none",
        capacity=0.05,
        capacity_window=200,
        max_seq_length=32,
        device="cpu",
    )
    head = module_at(model, -1, VocabularyPooling)
    features = model.tokenize(TEXTS)

    model.eval()
    before = model(dict(features))["sentence_embedding"]
    assert capacity_of(head).share.sum() == 0

    model.train()
    for _ in range(40):
        model(dict(features))
    model.eval()
    after = model(dict(features))["sentence_embedding"]

    frequent = (before > 0).float().mean(dim=0) > 0.5
    assert frequent.any() and (capacity_of(head).bias[frequent] > 0).all()
    assert (after[:, frequent] < before[:, frequent]).any()
    untouched = capacity_of(head).bias == 0
    assert torch.equal(after[:, untouched], before[:, untouched])


def test_passes_without_gradients_are_not_counted(tiny_mlm_dir: Path) -> None:
    # GradCache encodes every mini-batch once without gradients and once with them.
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturation="none",
        capacity=0.05,
        max_seq_length=32,
        device="cpu",
    )
    head = module_at(model, -1, VocabularyPooling)
    features = model.tokenize(TEXTS)
    model.train()

    with torch.no_grad():
        model(dict(features))
    assert capacity_of(head).share.sum() == 0

    model(dict(features))
    assert capacity_of(head).share.sum() > 0


def test_the_biases_are_saved_with_the_head(tiny_mlm_dir: Path, tmp_path: Path) -> None:
    model = build_vocabulary_encoder(
        str(tiny_mlm_dir),
        probability_threshold=0.01,
        saturation="none",
        capacity=0.05,
        capacity_window=50,
        max_seq_length=32,
        device="cpu",
    )
    head = module_at(model, -1, VocabularyPooling)
    model.train()
    for _ in range(10):
        model(model.tokenize(TEXTS))

    head.save(str(tmp_path))
    loaded = VocabularyPooling.load(str(tmp_path))

    assert capacity_of(head).bias.sum() > 0
    assert torch.equal(capacity_of(loaded).bias, capacity_of(head).bias)
    assert torch.equal(capacity_of(loaded).share, capacity_of(head).share)
    assert loaded.get_config_dict() == head.get_config_dict()


def test_without_a_capacity_nothing_is_tracked(tiny_mlm_dir: Path) -> None:
    model = build_vocabulary_encoder(str(tiny_mlm_dir), probability_threshold=0.01, max_seq_length=32, device="cpu")

    model.train()
    model(model.tokenize(TEXTS))

    assert model[-1].term_capacity is None


@pytest.mark.parametrize("shift", [5.0, "auto"])
def test_a_shift_is_refused_on_a_head_with_a_probability_threshold(
    tiny_mlm_dir: Path, shift: float | str, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_auto_without_texts_is_refused_before_loading(tiny_mlm_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from muscari.heads.vocabulary import build

    def no_loading(*args: object, **kwargs: object) -> None:
        raise AssertionError("the encoder was loaded before the settings were checked")

    monkeypatch.setattr(build, "Transformer", no_loading)
    with pytest.raises(ValueError, match="need shift_texts"):
        build_vocabulary_encoder(str(tiny_mlm_dir), shift="auto", device="cpu")
