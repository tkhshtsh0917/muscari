"""Retriever evaluation: caps, reranking and retrieval against direct computations."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, write_jsonl

from muscari.analysis.probe import ranking_metrics

if TYPE_CHECKING:
    from sentence_transformers.sparse_encoder import SparseEncoder


pytest.importorskip("sentence_transformers")


@pytest.fixture
def mlm_model(tiny_mlm_dir: Path) -> SparseEncoder:
    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    return SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask", max_seq_length=32), SpladePooling("max")],
        prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT},
        similarity_fn_name="dot",
        device="cpu",
    )


def _dense(model: SparseEncoder, method: str, texts: Iterable[str]) -> torch.Tensor:
    return getattr(model, method)(list(texts), convert_to_tensor=True, convert_to_sparse_tensor=False).float().cpu()


def test_caps_parse_and_keep_the_largest_weights(sparse_eval: SimpleNamespace) -> None:
    assert sparse_eval.parse_cap("full") == (None, None)
    assert sparse_eval.parse_cap("64/400") == (64, 400)
    assert sparse_eval.parse_cap("full/16") == (None, 16)
    for bad in ("64", "0/4", "a/b", "1/2/3"):
        with pytest.raises(argparse.ArgumentTypeError):
            sparse_eval.parse_cap(bad)
    assert [sparse_eval.cap_label(cap) for cap in ((None, None), (64, None), (8, 4))] == ["full", "64/full", "8/4"]

    vectors = torch.tensor([[0.0, 3.0, 1.0, 2.0], [5.0, 0.0, 0.0, 0.0]])
    assert torch.equal(sparse_eval.keep_largest(vectors, 2), torch.tensor([[0.0, 3.0, 0.0, 2.0], [5.0, 0, 0, 0]]))
    assert sparse_eval.keep_largest(vectors, None) is vectors
    assert sparse_eval.keep_largest(vectors, 9) is vectors


def test_rerank_matches_a_direct_computation_for_every_cap(
    sparse_eval: SimpleNamespace, mlm_model: SparseEncoder, reranking_file: Path
) -> None:
    examples = sparse_eval.reranking_examples(data_files=[str(reranking_file)], group_column="q_id")
    caps = [(None, None), (3, 5), (None, 2)]

    result = sparse_eval.rerank(mlm_model, examples, caps=caps, chunk_size=3, seed=42)

    queries = list(dict.fromkeys(item.query for item in examples))
    documents = list(dict.fromkeys(document for item in examples for document in item.documents))
    query_vectors = _dense(mlm_model, "encode_query", queries)
    document_vectors = _dense(mlm_model, "encode_document", documents)
    generator = torch.Generator().manual_seed(42)
    shuffles = [torch.randperm(len(item.documents), generator=generator) for item in examples]
    assert (result["queries"], result["documents"], result["dimensions"]) == (8, len(documents), 23)
    for cap in caps:
        label = sparse_eval.cap_label(cap)
        capped_queries = sparse_eval.keep_largest(query_vectors, cap[0])
        capped_documents = sparse_eval.keep_largest(document_vectors, cap[1])
        for item, shuffle in zip(examples, shuffles, strict=True):
            rows = [documents.index(document) for document in item.documents]
            scores = (capped_documents[rows] @ capped_queries[queries.index(item.query)]).double()
            expected = ranking_metrics(scores[shuffle], torch.tensor(item.labels)[shuffle])
            assert result["per_query"][label][item.query_id] == pytest.approx(expected)
        query_share = (capped_queries > 0).double().mean(dim=0)
        document_share = (capped_documents > 0).double().mean(dim=0)
        assert result["caps"][label]["query_active_dims"] == pytest.approx(
            (capped_queries > 0).sum(1).double().mean().item()
        )
        assert result["caps"][label]["document_active_dims"] == pytest.approx(
            (capped_documents > 0).sum(1).double().mean().item()
        )
        assert result["caps"][label]["avg_flops"] == pytest.approx((query_share * document_share).sum().item())
    assert result["caps"]["3/5"]["query_active_dims"] <= 3 and result["caps"]["full/2"]["document_active_dims"] <= 2
    assert result == sparse_eval.rerank(
        mlm_model, examples, caps=caps, chunk_size=1000, seed=42
    )  # chunks change nothing


def test_reranking_examples_take_titles_and_samples(sparse_eval: SimpleNamespace, reranking_file: Path) -> None:
    plain = sparse_eval.reranking_examples(data_files=[str(reranking_file)], group_column="q_id")
    titled = sparse_eval.reranking_examples(data_files=[str(reranking_file)], group_column="q_id", title_column="title")
    sample = sparse_eval.reranking_examples(data_files=[str(reranking_file)], group_column="q_id", max_queries=3)

    by_id = {item.query_id: item for item in plain}
    for item in titled:
        index = item.query_id[1:]
        assert item.documents == tuple(f"題{index} {document}" for document in by_id[item.query_id].documents)
    assert len(plain) == 8 and len(sample) == 3 and {item.query_id for item in sample} <= set(by_id)


def test_retrieval_metrics_use_graded_gains(sparse_eval: SimpleNamespace) -> None:
    retrieval_metrics = sparse_eval.retrieval_metrics
    relevance = {"a": 2, "b": 1, "z": 0}
    metrics = retrieval_metrics(["x", "b", "a"], relevance, k=2, depth=3)

    ideal = 2 / math.log2(2) + 1 / math.log2(3)
    assert metrics["ndcg@2"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert metrics["mrr@2"] == pytest.approx(0.5)
    assert metrics["recall@3"] == pytest.approx(1.0)
    assert retrieval_metrics(["x"], relevance, k=10, depth=1)["recall@1"] == 0.0
    with pytest.raises(ValueError, match="no relevant"):
        retrieval_metrics(["a"], {"a": 0})


def test_retrieve_matches_an_exhaustive_ranking(
    sparse_eval: SimpleNamespace, mlm_model: SparseEncoder, retrieval_dir: Path
) -> None:
    queries, corpus, qrels = sparse_eval.retrieval_data(str(retrieval_dir))
    caps = [(None, None), (4, 6)]

    result = sparse_eval.retrieve(mlm_model, queries, corpus, qrels, caps=caps, top_k=12, chunk_size=7)

    evaluated = [query_id for query_id in queries if query_id in qrels and max(qrels[query_id].values()) > 0]
    assert (result["queries"], result["documents"]) == (10, 24) and set(result["per_query"]["full"]) == set(evaluated)
    assert corpus["n0"].startswith("題 ") and not corpus["d0"].startswith(" ")
    documents = list(corpus)
    document_vectors = _dense(mlm_model, "encode_document", corpus.values())
    query_vectors = _dense(mlm_model, "encode_query", [queries[query_id] for query_id in evaluated])
    for cap in caps:
        label = sparse_eval.cap_label(cap)
        scores = sparse_eval.keep_largest(query_vectors, cap[0]) @ sparse_eval.keep_largest(document_vectors, cap[1]).T
        for row, query_id in enumerate(evaluated):
            ranked = [documents[int(i)] for i in scores[row].argsort(descending=True, stable=True)[:12]]
            expected = sparse_eval.retrieval_metrics(ranked, qrels[query_id], k=10, depth=12)
            # Equal scores may be ordered differently by top-k; compare the scores reached instead.
            assert result["per_query"][label][query_id]["recall@12"] == pytest.approx(expected["recall@12"])
            assert result["per_query"][label][query_id]["ndcg@10"] == pytest.approx(expected["ndcg@10"], abs=1e-6)
    with pytest.raises(ValueError, match="top_k .5. must be at least k .10."):
        sparse_eval.retrieve(mlm_model, queries, corpus, qrels, top_k=5)
    # The command line says so before anything is evaluated, and only if a corpus is searched.
    from muscari.evaluation.options import plan_from_args

    options = ["--model", "m", "--out", "o", "--top-k", "5", "--retrieval", str(retrieval_dir)]
    with pytest.raises(SystemExit, match="--top-k must be at least 10"):
        plan_from_args(sparse_eval.build_parser().parse_args(options))
    assert plan_from_args(sparse_eval.build_parser().parse_args(options[:6])).top_k == 5
    sample, _, _ = sparse_eval.retrieval_data(str(retrieval_dir), max_queries=4)
    assert len(sample) == 4 and all(max(qrels[query_id].values()) > 0 for query_id in sample)


def test_retrieval_data_reads_ids_named_with_an_underscore(
    sparse_eval: SimpleNamespace, retrieval_dir: Path, tmp_path: Path
) -> None:
    """BEIR and older MTEB uploads name the id column ``_id``; the set must load the same."""
    renamed = tmp_path / "underscore-set"
    renamed.mkdir()
    for name in ("corpus", "queries"):
        lines = (retrieval_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [{("_id" if key == "id" else key): value for key, value in json.loads(line).items()} for line in lines]
        write_jsonl(renamed / f"{name}.jsonl", rows)
    (renamed / "qrels.jsonl").write_text((retrieval_dir / "qrels.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    assert sparse_eval.retrieval_data(str(renamed)) == sparse_eval.retrieval_data(str(retrieval_dir))
