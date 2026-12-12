"""Reranking probe: metrics, grouping of rows, sparse scores and fusion."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from muscari.analysis.probe import (
    PooledText,
    RerankingExample,
    fuse_scores,
    group_reranking_rows,
    ranking_metrics,
    reciprocal_rank_fusion,
    sparse_scores,
)


def test_ranking_metrics_against_a_hand_computed_case() -> None:
    scores = torch.tensor([3.0, 2.0, 1.0, 0.0])
    labels = torch.tensor([0, 1, 0, 1])

    metrics = ranking_metrics(scores, labels, k=3)

    # The top three are irrelevant, relevant, irrelevant; the ideal top three hold both relevant ones.
    assert metrics["ndcg@3"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert metrics["mrr@3"] == 0.5
    assert ranking_metrics(scores, labels, k=1) == {"ndcg@1": 0.0, "mrr@1": 0.0}
    assert ranking_metrics(-scores, labels, k=10)["ndcg@10"] == pytest.approx(
        (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )


def test_ties_keep_the_input_order_and_a_query_needs_a_relevant_candidate() -> None:
    assert ranking_metrics(torch.zeros(3), torch.tensor([0, 0, 1]), k=2)["mrr@2"] == 0.0
    assert ranking_metrics(torch.zeros(3), torch.tensor([1, 0, 0]), k=2)["mrr@2"] == 1.0

    with pytest.raises(ValueError):
        ranking_metrics(torch.zeros(3), torch.tensor([0, 0, 0]))


def test_rows_are_grouped_per_query() -> None:
    rows = [
        {"id": "a", "q": "東京", "p": "p1", "y": 0},
        {"id": "b", "q": "名古屋", "p": "p2", "y": 2},
        {"id": "a", "q": "東京", "p": "p3", "y": 1},
        {"id": "c", "q": "大阪", "p": "p4", "y": 0},  # no relevant candidate: dropped
        {"id": "b", "q": "名古屋", "p": "p5", "y": 0},
    ]
    columns: dict[str, Any] = {"query_column": "q", "document_column": "p", "label_column": "y"}

    examples = group_reranking_rows(rows, **columns, group_column="id")
    assert examples == [
        RerankingExample("東京", ("p1", "p3"), (0, 1), "a"),
        RerankingExample("名古屋", ("p2", "p5"), (1, 0), "b"),
    ]
    by_text = group_reranking_rows(rows, **columns)  # the query text identifies the query
    assert [(e.query, e.documents, e.labels, e.query_id) for e in by_text] == [
        ("東京", ("p1", "p3"), (0, 1), "東京"),
        ("名古屋", ("p2", "p5"), (1, 0), "名古屋"),
    ]
    assert group_reranking_rows(rows, **columns, group_column="id", max_queries=1) == examples[:1]

    titled = [dict(row, t=f"T{row['id']}") for row in rows]
    with_titles = group_reranking_rows(titled, **columns, group_column="id", title_column="t")
    assert with_titles[0].documents == ("Ta p1", "Ta p3")  # the JQaRA evaluator's "{title} {text}"

    with pytest.raises(ValueError, match="relevant candidate"):
        group_reranking_rows(rows[3:4], **columns)
    with pytest.raises(ValueError, match="no column"):
        group_reranking_rows(rows, **{**columns, "label_column": "relevance"})


def test_sparse_scores_are_weighted_dot_products() -> None:
    def vector(indices: list[int], values: list[float]) -> PooledText:
        return PooledText(torch.tensor(indices, dtype=torch.long), torch.tensor(values), torch.zeros(3, 2))

    query = vector([0, 2], [1.0, 2.0])
    documents = [vector([0, 1], [3.0, 5.0]), vector([2, 3], [4.0, 7.0]), vector([], []), vector([0, 2], [1.0, 1.0])]

    assert sparse_scores(query, documents, torch.ones(4, dtype=torch.float64)).tolist() == [3.0, 8.0, 0.0, 3.0]
    assert sparse_scores(query, documents, torch.tensor([2.0, 1.0, 0.5, 1.0], dtype=torch.float64)).tolist() == [
        6.0,
        4.0,
        0.0,
        3.0,
    ]


def test_fusion_combines_two_rankings_that_are_each_wrong() -> None:
    labels = torch.tensor([0, 1, 0, 0])
    dense = torch.tensor([0.9, 0.8, 0.2, 0.1])  # prefers candidate 0, then the relevant one
    sparse = torch.tensor([0.0, 5.0, 1.0, 6.0])  # prefers candidate 3, then the relevant one

    fused = fuse_scores(dense, sparse, 0.5)
    by_rank = reciprocal_rank_fusion([dense, sparse])

    z_dense = (dense.double() - dense.double().mean()) / dense.double().std()
    z_sparse = (sparse.double() - sparse.double().mean()) / sparse.double().std()
    expected = torch.tensor([1 / 61 + 1 / 64, 2 / 62, 1 / 63 + 1 / 63, 1 / 64 + 1 / 61], dtype=torch.float64)
    assert torch.allclose(fused, 0.5 * z_dense + 0.5 * z_sparse)
    assert torch.allclose(by_rank, expected)
    assert ranking_metrics(dense, labels)["mrr@10"] == ranking_metrics(sparse, labels)["mrr@10"] == 0.5
    assert ranking_metrics(fused, labels)["mrr@10"] == ranking_metrics(by_rank, labels)["mrr@10"] == 1.0
    assert torch.equal(fuse_scores(dense, sparse, 1.0).argsort(), dense.argsort())
    assert torch.equal(fuse_scores(dense, torch.ones(4), 0.3).argsort(), dense.argsort())  # a constant adds nothing
    assert torch.equal(fuse_scores(torch.tensor([2.0]), torch.tensor([3.0]), 0.5), torch.zeros(1, dtype=torch.float64))
