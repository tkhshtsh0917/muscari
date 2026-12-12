"""Reranking probe: what is pooled from each text."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, perfect_sae

from muscari import load_sae
from muscari.analysis.probe import (
    pool_texts,
)
from muscari.sae import save_sae

if TYPE_CHECKING:
    from muscari import EncoderActivationSource


TEXTS = ["東京 求人 検索", "名古屋 営業", "在宅 勤務 経験 資格 正社員", "給与"]


def test_pooled_vectors_match_a_manual_computation(source: EncoderActivationSource, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path)
    pooled = pool_texts(source, sae, DOCUMENT_PROMPT, TEXTS, chunk_size=3)

    for text, vector in zip(TEXTS, pooled, strict=True):
        batch = source.encode_texts([DOCUMENT_PROMPT], [text])
        states = batch.activations
        expected = torch.log1p(torch.cat([states.relu(), (-states).relu()], dim=1)).amax(dim=0)
        dense = torch.zeros(2 * HIDDEN_SIZE)
        dense[vector.indices] = vector.values

        assert torch.allclose(dense, expected, atol=1e-6)
        assert (vector.values > 0).all() and (vector.indices.diff() > 0).all()

        original = batch.hidden_sums[0] / batch.attended[0]
        without_content = (batch.hidden_sums[0] - states.sum(dim=0)) / batch.attended[0]
        assert torch.allclose(vector.embeddings[0], original, atol=1e-6)
        assert torch.allclose(vector.embeddings[1], original, atol=1e-5)  # the SAE reconstructs exactly
        assert torch.allclose(vector.embeddings[2], without_content, atol=1e-5)  # its decoder bias is zero


def test_empty_code_embedding_uses_the_decoder_bias(source: EncoderActivationSource, tmp_path: Path) -> None:
    bias = torch.arange(HIDDEN_SIZE, dtype=torch.float32)
    silent = load_sae(
        save_sae(
            tmp_path,
            encoder_weight=torch.zeros(8, HIDDEN_SIZE),
            encoder_bias=torch.zeros(8),
            decoder_weight=torch.zeros(HIDDEN_SIZE, 8),
            decoder_bias=bias,
            config={"k": 2},
        )
    )
    batch = source.encode_texts([QUERY_PROMPT], [TEXTS[0]])
    vector = pool_texts(source, silent, QUERY_PROMPT, [TEXTS[0]])[0]

    replaced = (batch.hidden_sums[0] - batch.activations.sum(dim=0) + batch.tokens_per_text[0] * bias) / batch.attended[
        0
    ]
    assert vector.indices.numel() == 0
    assert torch.allclose(vector.embeddings[1], replaced, atol=1e-5)  # nothing fires: only the bias comes back
    assert torch.allclose(vector.embeddings[2], replaced, atol=1e-5)


def test_the_pooled_sums_are_the_summed_activations(source: EncoderActivationSource, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path)
    batch = source.encode_texts([DOCUMENT_PROMPT], [TEXTS[0]])
    vector = pool_texts(source, sae, DOCUMENT_PROMPT, [TEXTS[0]])[0]

    expected = sae.encode(batch.activations.to(sae.encoder_weight.device)).sum(dim=0).cpu()

    assert vector.sums is not None and vector.sums.shape == vector.indices.shape
    assert torch.allclose(vector.sums, expected[vector.indices], atol=1e-5)
    assert (vector.sums >= torch.expm1(vector.values) - 1e-5).all()  # a sum is at least its largest term
