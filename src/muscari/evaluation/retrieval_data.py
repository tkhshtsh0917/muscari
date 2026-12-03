"""Retrieval data in the MTEB layout, and the metrics of one ranked list."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

Qrels = dict[str, dict[str, int]]


def retrieval_metrics(
    ranked: Sequence[str],
    relevance: Mapping[str, int],
    *,
    k: int = 10,
    depth: int = 100,
) -> dict[str, float]:
    """nDCG@k with graded gains, MRR@k and recall@depth of one ranked list of document ids.

    Gains are the qrels scores, as in ``pytrec_eval``; documents with a score of zero or less
    are not relevant.

    Raises:
        ValueError: if no document is relevant.
    """
    gains = sorted((score for score in relevance.values() if score > 0), reverse=True)
    if not gains:
        raise ValueError("The query has no relevant document.")

    dcg = sum(max(relevance.get(doc, 0), 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:k]))
    ideal = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:k]))
    first = next((rank for rank, doc in enumerate(ranked[:k]) if relevance.get(doc, 0) > 0), None)
    found = sum(1 for doc in ranked[:depth] if relevance.get(doc, 0) > 0)

    return {
        f"ndcg@{k}": dcg / ideal,
        f"mrr@{k}": 0.0 if first is None else 1.0 / (first + 1),
        f"recall@{depth}": found / len(gains),
    }


def _table(source: str, name: str, split: str) -> Any:
    from datasets import load_dataset

    directory = Path(source)
    if directory.is_dir():
        return load_dataset("json", data_files=str(directory / f"{name}.jsonl"), split="train")

    return load_dataset(source, name, split=split)


def _identifier(row: Any) -> str:
    """The id of a corpus or query row: ``id``, or ``_id`` as BEIR and older MTEB uploads name it."""
    return str(row["id"] if "id" in row else row["_id"])


def _sample(queries: dict[str, str], qrels: Qrels, max_queries: int, seed: int) -> dict[str, str]:
    """A seeded sample of the queries that have a relevant document."""
    answerable = [query_id for query_id in queries if any(score > 0 for score in qrels.get(query_id, {}).values())]
    generator = torch.Generator().manual_seed(seed)
    chosen = {answerable[int(i)] for i in torch.randperm(len(answerable), generator=generator)[:max_queries]}

    return {query_id: text for query_id, text in queries.items() if query_id in chosen}


def retrieval_data(
    source: str,
    *,
    split: str = "test",
    without_title: bool = False,
    max_queries: int | None = None,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, str], Qrels]:
    """Queries, corpus and qrels of a dataset in the MTEB layout, from the Hub or a local directory.

    A Hub dataset has the configurations ``corpus`` (``id``, ``text``, optional ``title``),
    ``queries`` (``id``, ``text``) and ``qrels`` (``query-id``, ``corpus-id``, ``score``); a local
    directory has ``corpus.jsonl``, ``queries.jsonl`` and ``qrels.jsonl`` with those columns.
    Where a set names its id column ``_id``, that column is read instead.
    A document with a title is ``"{title} {text}"``. With ``max_queries`` a sample of the queries
    that have a relevant document is drawn with ``seed``; the corpus is always used whole.
    """
    corpus: dict[str, str] = {}
    for row in _table(source, "corpus", split):
        title = "" if without_title else str(row.get("title") or "").strip()
        corpus[_identifier(row)] = f"{title} {row['text']}" if title else str(row["text"])

    qrels: Qrels = {}
    for row in _table(source, "qrels", split):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {_identifier(row): str(row["text"]) for row in _table(source, "queries", split)}
    if max_queries:
        queries = _sample(queries, qrels, max_queries, seed)

    return queries, corpus, qrels
