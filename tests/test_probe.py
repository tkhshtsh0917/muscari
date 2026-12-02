"""Reranking probe: metrics, grouping, pooling and the dense and sparse rankings."""

from __future__ import annotations

import math

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, perfect_sae

from muscari import load_sae
from muscari.analysis.probe import (
    PooledText,
    RerankingExample,
    fuse_scores,
    group_reranking_rows,
    pool_texts,
    probe_reranking,
    ranking_metrics,
    reciprocal_rank_fusion,
    sparse_scores,
)
from muscari.sae import save_sae

TEXTS = ["東京 求人 検索", "名古屋 営業", "在宅 勤務 経験 資格 正社員", "給与"]


def test_ranking_metrics_against_a_hand_computed_case():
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


def test_ties_keep_the_input_order_and_a_query_needs_a_relevant_candidate():
    assert ranking_metrics(torch.zeros(3), torch.tensor([0, 0, 1]), k=2)["mrr@2"] == 0.0
    assert ranking_metrics(torch.zeros(3), torch.tensor([1, 0, 0]), k=2)["mrr@2"] == 1.0

    with pytest.raises(ValueError):
        ranking_metrics(torch.zeros(3), torch.tensor([0, 0, 0]))


def test_rows_are_grouped_per_query():
    rows = [
        {"id": "a", "q": "東京", "p": "p1", "y": 0},
        {"id": "b", "q": "名古屋", "p": "p2", "y": 2},
        {"id": "a", "q": "東京", "p": "p3", "y": 1},
        {"id": "c", "q": "大阪", "p": "p4", "y": 0},  # no relevant candidate: dropped
        {"id": "b", "q": "名古屋", "p": "p5", "y": 0},
    ]
    columns = {"query_column": "q", "document_column": "p", "label_column": "y"}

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


def test_pooled_vectors_match_a_manual_computation(source, tmp_path):
    sae = perfect_sae(tmp_path)
    pooled = pool_texts(source, sae, DOCUMENT_PROMPT, TEXTS, token_chunk=3)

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


def test_empty_code_embedding_uses_the_decoder_bias(source, tmp_path):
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


def test_sparse_scores_are_weighted_dot_products():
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


def test_fusion_combines_two_rankings_that_are_each_wrong():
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


def test_the_probe_reports_fused_rankings_with_paired_gains(source, tmp_path):
    examples = [
        RerankingExample("東京 求人", ("東京 求人 検索", "名古屋 営業", "経理 給与 残業", "在宅 勤務"), (1, 0, 0, 0)),
        RerankingExample("営業 経験", ("派遣 休日", "営業 経験 資格", "東京 開発"), (0, 1, 0)),
        RerankingExample("在宅 経理", ("東京 開発", "在宅 勤務", "経理 給与 残業"), (0, 1, 1)),
    ]

    result = probe_reranking(
        source, perfect_sae(tmp_path), examples, query_kind=QUERY_PROMPT, document_kind=DOCUMENT_PROMPT
    )

    hybrid = result["hybrid"]
    assert list(hybrid["weighted"]) == ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
    for entry in (hybrid["rrf"], *hybrid["weighted"].values()):
        for metric in ("ndcg@10", "mrr@10"):
            assert 0 <= entry[metric] <= 1 and entry[f"{metric}_stderr"] >= 0
            assert entry["over_dense"][metric] == pytest.approx(entry[metric] - result["dense"]["original"][metric])
            assert entry["over_sparse"][metric] == pytest.approx(entry[metric] - result["sparse"]["plain"][metric])
            assert entry["over_dense"][f"{metric}_stderr"] >= 0


def test_a_perfect_sae_recovers_the_dense_ranking(source, tmp_path):
    examples = [
        RerankingExample("東京 求人", ("東京 求人 検索", "名古屋 営業", "経理 給与 残業", "在宅 勤務"), (1, 0, 0, 0)),
        RerankingExample("営業 経験", ("派遣 休日", "営業 経験 資格", "東京 開発"), (0, 1, 0)),
    ]

    result = probe_reranking(
        source, perfect_sae(tmp_path), examples, query_kind=QUERY_PROMPT, document_kind=DOCUMENT_PROMPT
    )

    assert (result["queries"], result["documents"]) == (2, 7)
    assert result["candidates_per_query"] == 3.5 and result["relevant_per_query"] == 1.0
    assert result["dense"]["spliced"] == pytest.approx(result["dense"]["original"])
    assert result["dense"]["recovered"]["ndcg@10"] == pytest.approx(1.0)
    assert result["dense"]["cosine"]["document"]["min"] == pytest.approx(1.0, abs=1e-5)
    assert set(result["sparse"]["plain"]) == {"ndcg@10", "mrr@10", "ndcg@10_stderr", "mrr@10_stderr"}
    assert set(result["dense"]["recovered"]) == {"ndcg@10", "mrr@10"}
    assert 0 < result["sparse"]["l0"]["query"] <= result["sparse"]["l0"]["document"] <= 2 * HIDDEN_SIZE
    assert all(0 <= result["sparse"][name]["ndcg@10"] <= 1 for name in ("plain", "idf", "bm25", "sum_dot"))
    assert (result["sparse"]["bm25"]["k1"], result["sparse"]["bm25"]["b"]) == (8.0, 0.7)
    assert result["sparse"]["bm25"]["transform"] == "sqrt"
    assert result["sparse"]["bm25"]["idf"] == "lucene"
    assert result["sparse"]["bm25"]["majority_latents"] >= 0

    bm25, plain = result["sparse"]["bm25"], result["sparse"]["plain"]
    assert bm25["over_plain"]["ndcg@10"] == pytest.approx(bm25["ndcg@10"] - plain["ndcg@10"])
    assert {"over_plain", "over_idf", "over_dense"} <= set(bm25)


def test_the_pooled_sums_are_the_summed_activations(source, tmp_path):
    sae = perfect_sae(tmp_path)
    batch = source.encode_texts([DOCUMENT_PROMPT], [TEXTS[0]])
    vector = pool_texts(source, sae, DOCUMENT_PROMPT, [TEXTS[0]])[0]

    expected = sae.encode(batch.activations.to(sae.encoder_weight.device)).sum(dim=0).cpu()

    assert vector.sums is not None and vector.sums.shape == vector.indices.shape
    assert torch.allclose(vector.sums, expected[vector.indices], atol=1e-5)
    assert (vector.sums >= torch.expm1(vector.values) - 1e-5).all()  # a sum is at least its largest term


def test_ties_are_not_broken_by_the_order_of_the_dataset(source, tmp_path):
    silent = load_sae(
        save_sae(
            tmp_path,
            encoder_weight=torch.zeros(8, HIDDEN_SIZE),
            encoder_bias=torch.zeros(8),
            decoder_weight=torch.zeros(HIDDEN_SIZE, 8),
            decoder_bias=torch.zeros(HIDDEN_SIZE),
            config={"k": 2},
        )
    )
    documents = tuple(
        f"東京 求人 {word}" for word in "名古屋 検索 営業 開発 経理 給与 勤務 経験 資格 正社員 派遣 在宅".split()
    )
    relevant_first = [RerankingExample(f"休日 {n}", documents, (1,) + (0,) * 11) for n in range(40)]

    result = probe_reranking(source, silent, relevant_first)

    # Every sparse score is zero. Ranking in dataset order would put the relevant document first.
    assert 0.1 < result["sparse"]["plain"]["mrr@10"] < 0.5
    assert 0.01 < result["sparse"]["plain"]["mrr@10_stderr"] < 0.1
    assert result["sparse"]["l0"] == {"query": 0.0, "document": 0.0}


def test_an_empty_list_of_examples_is_rejected(source, tmp_path):
    with pytest.raises(ValueError):
        probe_reranking(source, perfect_sae(tmp_path), [])
