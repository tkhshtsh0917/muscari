"""Sparse vectors as the keyed weights that search engine helpers take."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from tiny import build_tiny_encoder, perfect_sae

pytest.importorskip("sentence_transformers")

from muscari.heads import build_sparse_encoder, keyed_weights  # noqa: E402

DENSE = torch.tensor([[0.0, 2.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.25]])


def test_rows_are_keyed_by_dimension_with_the_largest_weight_first() -> None:
    assert keyed_weights(DENSE) == [[("1", 2.0), ("4", 1.0), ("3", 0.5)], [], [("0", 3.0), ("4", 0.25)]]


def test_sparse_and_dense_inputs_give_the_same_pairs() -> None:
    assert keyed_weights(DENSE.to_sparse()) == keyed_weights(DENSE)
    assert keyed_weights(DENSE[0]) == keyed_weights(DENSE[0].to_sparse()) == keyed_weights(DENSE[:1])


def test_top_k_keeps_the_largest_entries() -> None:
    assert keyed_weights(DENSE, top_k=1) == [[("1", 2.0)], [], [("0", 3.0)]]

    with pytest.raises(ValueError, match="top_k"):
        keyed_weights(DENSE, top_k=0)


def test_explicit_zeros_of_a_sparse_tensor_are_left_out() -> None:
    indices = torch.tensor([[0, 0], [1, 3]])
    sparse = torch.sparse_coo_tensor(indices, torch.tensor([0.0, 1.5]), (1, 5), check_invariants=True)

    assert keyed_weights(sparse) == [[("3", 1.5)]]


def test_an_sae_head_keeps_its_latent_ids_where_decode_names_vocabulary_tokens(tmp_path: Path) -> None:
    encoder = build_tiny_encoder(tmp_path / "encoder")
    model = build_sparse_encoder(perfect_sae(tmp_path / "sae"), str(encoder), device="cpu")
    vectors = model.encode_document(["名古屋 の 求人", "東京 の 営業"])

    keyed = keyed_weights(vectors, top_k=4)
    dense = vectors.to_dense()

    for row, pairs in enumerate(keyed):
        assert [weight for _, weight in pairs] == dense[row].topk(len(pairs)).values.tolist()
        assert all(dense[row, int(key)] == weight for key, weight in pairs)

    # The tokenizer has fewer entries than the SAE has latents: decode cannot name them all.
    # A batch of vectors decodes to one list of pairs per vector.
    per_vector = cast(list[list[tuple[str | None, float]]], model.decode(vectors, top_k=4))
    decoded = [name for pairs in per_vector for name, _ in pairs]
    assert len(model.tokenizer) < dense.shape[1]
    assert None in decoded
