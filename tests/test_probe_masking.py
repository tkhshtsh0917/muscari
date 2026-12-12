"""Masking latents in the probe: what leaves the vectors, what is reported, what stays the same."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, perfect_sae

from muscari.analysis.probe import (
    RerankingExample,
    flops,
    pool_collection,
    probe_collection,
    probe_reranking,
    text_frequencies,
    without,
)

if TYPE_CHECKING:
    from muscari import EncoderActivationSource
    from muscari.analysis.probe import PooledCollection


EXAMPLES = [
    RerankingExample("東京 求人", ("東京 求人 検索", "名古屋 営業", "経理 給与 残業", "在宅 勤務"), (1, 0, 0, 0)),
    RerankingExample("営業 経験", ("派遣 休日", "営業 経験 資格", "東京 開発"), (0, 1, 0)),
    RerankingExample("在宅 経理", ("東京 開発", "在宅 勤務", "経理 給与 残業"), (0, 1, 1)),
]


@pytest.fixture
def collection(source: EncoderActivationSource, tmp_path: Path) -> PooledCollection:
    return pool_collection(source, perfect_sae(tmp_path), EXAMPLES, QUERY_PROMPT, DOCUMENT_PROMPT)


def test_frequencies_and_flops_follow_their_definitions(collection: PooledCollection) -> None:
    queries, documents = text_frequencies(collection)
    latent = int(documents.argmax())
    active = sum(latent in vector.indices.tolist() for vector in collection.documents.values())

    assert documents[latent].item() == pytest.approx(active / len(collection.documents))
    assert 0 <= queries.min() and queries.max() <= 1
    assert flops(collection) == pytest.approx(float((queries * documents).sum()))


def test_a_masked_latent_is_active_nowhere_and_the_rest_is_untouched(collection: PooledCollection) -> None:
    _, documents = text_frequencies(collection)
    latent = int(documents.argmax())
    masked = without(collection, [latent])

    for before, after in zip(collection.documents.values(), masked.documents.values(), strict=True):
        keep = before.indices != latent

        assert latent not in after.indices.tolist()
        assert torch.equal(after.indices, before.indices[keep]) and torch.equal(after.values, before.values[keep])
        assert before.sums is not None and after.sums is not None
        assert torch.equal(after.sums, before.sums[keep]) and torch.equal(after.embeddings, before.embeddings)

    queries, documents = text_frequencies(collection)
    assert flops(masked) == pytest.approx(flops(collection) - float(queries[latent] * documents[latent]))
    assert without(collection, []) is collection


def test_the_probe_reports_what_it_masked_and_keeps_the_dense_rankings(
    source: EncoderActivationSource, tmp_path: Path, collection: PooledCollection
) -> None:
    sae = perfect_sae(tmp_path)
    queries, documents = text_frequencies(collection)
    latent = int(documents.argmax())

    plain = probe_reranking(source, sae, EXAMPLES, query_kind=QUERY_PROMPT, document_kind=DOCUMENT_PROMPT)
    masked = probe_reranking(
        source,
        sae,
        EXAMPLES,
        query_kind=QUERY_PROMPT,
        document_kind=DOCUMENT_PROMPT,
        masked_latents=[latent, latent],
    )

    (record,) = masked["sparse"]["masked_latents"]
    assert record["latent"] == latent
    assert record["document_frequency"] == pytest.approx(float(documents[latent]))
    assert record["query_frequency"] == pytest.approx(float(queries[latent]))
    assert masked["sparse"]["avg_flops"] == pytest.approx(plain["sparse"]["avg_flops"] - record["avg_flops"])
    assert masked["dense"] == plain["dense"] and plain["sparse"]["masked_latents"] == []
    assert masked["sparse"] == {
        **probe_collection(without(collection, [latent]), EXAMPLES)["sparse"],
        "masked_latents": [record],
    }


def test_a_latent_outside_the_sae_is_refused(collection: PooledCollection) -> None:
    with pytest.raises(ValueError, match="cannot mask"):
        without(collection, [collection.num_latents])
