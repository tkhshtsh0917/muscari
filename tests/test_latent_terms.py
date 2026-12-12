"""BM25 over summed activations: the formula, its statistics, and its place in the probe."""

from __future__ import annotations

import math

import pytest
import torch

from muscari.analysis import LatentTermBM25, lucene_idf, okapi_idf
from muscari.analysis.probe import PooledText


def _text(indices: list[int], sums: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor(indices, dtype=torch.long), torch.tensor(sums)


DOCUMENTS = [_text([0, 1], [4.0, 9.0]), _text([1, 2], [1.0, 16.0]), _text([3], [4.0])]
QUERY = _text([1, 2], [4.0, 1.0])


def test_idf_is_the_okapi_form() -> None:
    idf = okapi_idf(torch.tensor([0.0, 1.0, 3.0]), 3)

    assert idf.tolist() == pytest.approx([math.log(3.5 / 0.5), math.log(2.5 / 1.5), math.log(0.5 / 3.5)])


def test_the_lucene_form_is_never_negative() -> None:
    idf = lucene_idf(torch.tensor([0.0, 1.0, 3.0]), 3)

    assert idf.tolist() == pytest.approx([math.log(1 + 3.5 / 0.5), math.log(1 + 2.5 / 1.5), math.log(1 + 0.5 / 3.5)])
    assert bool((idf > 0).all())


def test_a_latent_of_most_passages_lowers_the_score_only_with_the_okapi_form() -> None:
    documents = [_text([0], [4.0]), _text([0], [4.0]), _text([0, 1], [4.0, 4.0])]
    query = _text([0], [1.0])

    okapi = LatentTermBM25(documents, num_latents=2, idf_form="okapi")
    lucene = LatentTermBM25(documents, num_latents=2)

    assert okapi.majority_latents == lucene.majority_latents == 1
    assert bool((okapi.scores(query, documents) < 0).all())
    assert bool((lucene.scores(query, documents) > 0).all())


def test_scores_follow_the_formula_of_the_paper() -> None:
    bm25 = LatentTermBM25(DOCUMENTS, num_latents=4, k1=8.0, b=0.7, idf_form="okapi")
    # Weights are square roots: documents (2, 3), (1, 4), (2); the query (2, 1).
    lengths = [5.0, 5.0, 2.0]
    average = sum(lengths) / 3
    idf = [math.log((3 - n + 0.5) / (n + 0.5)) for n in (1, 2, 1, 1)]

    def term(frequency: float, length: float) -> float:
        return frequency * 9.0 / (frequency + 8.0 * (0.3 + 0.7 * length / average))

    expected = [
        2.0 * idf[1] * term(3.0, lengths[0]),
        2.0 * idf[1] * term(1.0, lengths[1]) + 1.0 * idf[2] * term(4.0, lengths[1]),
        0.0,
    ]

    assert bm25.average_length == pytest.approx(average)
    assert bm25.scores(QUERY, DOCUMENTS).tolist() == pytest.approx(expected)


def test_the_default_idf_is_the_lucene_form() -> None:
    bm25 = LatentTermBM25(DOCUMENTS, num_latents=4)

    assert bm25.idf_form == "lucene"
    assert bm25.idf.tolist() == pytest.approx(lucene_idf(bm25.document_frequency, len(DOCUMENTS)).tolist())


def test_the_dot_product_uses_the_same_weights_without_the_statistics() -> None:
    bm25 = LatentTermBM25(DOCUMENTS, num_latents=4)

    assert bm25.dot(QUERY, DOCUMENTS).tolist() == pytest.approx([2.0 * 3.0, 2.0 * 1.0 + 1.0 * 4.0, 0.0])


@pytest.mark.parametrize(("transform", "expected"), [("none", 4.0 * 9.0), ("log1p", math.log(5.0) * math.log(10.0))])
def test_the_transform_is_chosen_by_name(transform: str, expected: float) -> None:
    bm25 = LatentTermBM25(DOCUMENTS, num_latents=4, transform=transform)

    assert float(bm25.dot(QUERY, DOCUMENTS[:1])[0]) == pytest.approx(expected)


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one document"):
        LatentTermBM25([], num_latents=4)
    with pytest.raises(ValueError, match="transform"):
        LatentTermBM25(DOCUMENTS, num_latents=4, transform="cube")
    with pytest.raises(ValueError, match="idf_form"):
        LatentTermBM25(DOCUMENTS, num_latents=4, idf_form="smooth")


def test_a_pooled_text_carries_no_sums_unless_they_were_computed() -> None:
    vector = PooledText(torch.tensor([0]), torch.tensor([1.0]), torch.zeros(3, 2))

    assert vector.sums is None
