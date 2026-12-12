"""Explaining a match: the shared latents add up to the score and point at the right tokens."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, perfect_sae

from muscari.analysis import pool_texts, shared_latents, token_latents

if TYPE_CHECKING:
    from muscari import EncoderActivationSource
    from muscari.analysis.probe import PooledText


QUERY = "名古屋 求人"
DOCUMENT = "名古屋 求人 営業 正社員"


def dense(pooled: PooledText, num_latents: int) -> torch.Tensor:
    vector = torch.zeros(num_latents)
    vector[pooled.indices] = pooled.values
    return vector


def test_the_weights_of_all_shared_latents_add_up_to_the_score(source: EncoderActivationSource, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path / "sae")
    shared = shared_latents(
        source,
        sae,
        QUERY,
        DOCUMENT,
        query_prompt=QUERY_PROMPT,
        document_prompt=DOCUMENT_PROMPT,
        top=None,
    )

    query = dense(pool_texts(source, sae, QUERY_PROMPT, [QUERY])[0], sae.num_latents)
    document = dense(pool_texts(source, sae, DOCUMENT_PROMPT, [DOCUMENT])[0], sae.num_latents)

    assert shared
    assert abs(sum(entry.weight for entry in shared) - float(query @ document)) < 1e-4
    assert {entry.latent for entry in shared} == set(((query > 0) & (document > 0)).nonzero().flatten().tolist())


def test_entries_come_largest_first_and_top_limits_them(source: EncoderActivationSource, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path / "sae")
    everything = shared_latents(source, sae, QUERY, DOCUMENT, top=None)
    first = shared_latents(source, sae, QUERY, DOCUMENT, top=3)

    weights = [entry.weight for entry in everything]

    assert weights == sorted(weights, reverse=True)
    assert first == everything[:3]


def test_each_entry_names_the_token_on_which_the_latent_is_strongest(
    source: EncoderActivationSource, tmp_path: Path
) -> None:
    sae = perfect_sae(tmp_path / "sae")
    query = token_latents(source, sae, QUERY)
    document = token_latents(source, sae, DOCUMENT)

    assert query.tokens == QUERY.split() and document.tokens == DOCUMENT.split()

    for entry in shared_latents(source, sae, QUERY, DOCUMENT, top=None):
        assert query.tokens[int(query.features[:, entry.latent].argmax())] == entry.query_token
        assert document.tokens[int(document.features[:, entry.latent].argmax())] == entry.document_token


def test_a_text_without_content_tokens_shares_nothing(source: EncoderActivationSource, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path / "sae")

    assert shared_latents(source, sae, "", DOCUMENT) == []
    assert shared_latents(source, sae, QUERY, "") == []
