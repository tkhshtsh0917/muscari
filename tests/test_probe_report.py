"""Reranking probe: the report, its paired gains and how ties are broken."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, perfect_sae

from muscari import load_sae
from muscari.analysis.probe import (
    RerankingExample,
    probe_reranking,
)
from muscari.sae import save_sae

if TYPE_CHECKING:
    from muscari import EncoderActivationSource


def test_the_probe_reports_fused_rankings_with_paired_gains(source: EncoderActivationSource, tmp_path: Path) -> None:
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


def test_a_perfect_sae_recovers_the_dense_ranking(source: EncoderActivationSource, tmp_path: Path) -> None:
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
    assert 0 < result["sparse"]["query_active_dims"] <= result["sparse"]["document_active_dims"] <= 2 * HIDDEN_SIZE
    assert all(0 <= result["sparse"][name]["ndcg@10"] <= 1 for name in ("plain", "idf", "bm25", "sum_dot"))
    assert (result["sparse"]["bm25"]["k1"], result["sparse"]["bm25"]["b"]) == (8.0, 0.7)
    assert result["sparse"]["bm25"]["transform"] == "sqrt"
    assert result["sparse"]["bm25"]["idf"] == "lucene"
    assert result["sparse"]["bm25"]["majority_latents"] >= 0

    bm25, plain = result["sparse"]["bm25"], result["sparse"]["plain"]
    assert bm25["over_plain"]["ndcg@10"] == pytest.approx(bm25["ndcg@10"] - plain["ndcg@10"])
    assert {"over_plain", "over_idf", "over_dense"} <= set(bm25)


def test_ties_are_not_broken_by_the_order_of_the_dataset(source: EncoderActivationSource, tmp_path: Path) -> None:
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
    assert result["sparse"]["query_active_dims"] == result["sparse"]["document_active_dims"] == 0.0


def test_an_empty_list_of_examples_is_rejected(source: EncoderActivationSource, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        probe_reranking(source, perfect_sae(tmp_path), [])
