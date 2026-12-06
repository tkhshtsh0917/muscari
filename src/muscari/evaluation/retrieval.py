"""Retrieve from a whole corpus, keeping a running top-k per query on the model's device."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from ..training.caps import FULL, Cap
from .capped import CappedVectors
from .encoding import chunks, encode
from .retrieval_data import retrieval_metrics
from .sparsity import mean_metrics

# The depth of the metrics (nDCG@10, MRR@10); a ranking kept per query must be at least as long.
METRIC_DEPTH = 10


class _TopK:
    """The best ``depth`` scores and document rows of every query, for one cap."""

    def __init__(self, n_queries: int, depth: int, device: torch.device) -> None:
        self.depth = depth
        self.scores = torch.full((n_queries, 0), -math.inf, device=device)
        self.rows = torch.empty((n_queries, 0), dtype=torch.long, device=device)

    def merge(self, scores: torch.Tensor, rows: torch.Tensor) -> None:
        merged_scores = torch.cat([self.scores, scores], dim=1)
        merged_rows = torch.cat([self.rows, rows], dim=1)
        kept = merged_scores.topk(min(self.depth, merged_scores.shape[1]), dim=1)

        self.scores = kept.values
        self.rows = merged_rows.gather(1, kept.indices)


def _answerable(queries: Mapping[str, str], qrels: Mapping[str, Mapping[str, int]]) -> list[str]:
    """Ids of the queries with at least one relevant document."""
    return [query_id for query_id in queries if any(score > 0 for score in qrels.get(query_id, {}).values())]


@torch.no_grad()
def retrieve(
    model: SparseEncoder,
    queries: Mapping[str, str],
    corpus: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    caps: Sequence[Cap] = (FULL,),
    top_k: int = 100,
    batch_size: int = 32,
    chunk_size: int = 1024,
    k: int = METRIC_DEPTH,
) -> dict[str, Any]:
    """Rank the whole ``corpus`` for every query that has a relevant document in ``qrels``.

    The corpus is encoded ``chunk_size`` documents at a time and merged into a running top-``top_k``
    per query on the model's device, so neither the corpus vectors nor the full score matrix
    are kept.

    Raises:
        ValueError: if no query has a relevant document, or if ``top_k`` is below ``k``: the
            metrics at ``k`` would then be computed on a shorter list without saying so.
    """
    if top_k < k:
        raise ValueError(f"top_k ({top_k}) must be at least k ({k}).")

    query_ids = _answerable(queries, qrels)
    if not query_ids:
        raise ValueError("No query has a relevant document in the qrels.")

    document_ids = list(corpus)
    query_vectors = encode(model.encode_query, [queries[query_id] for query_id in query_ids], batch_size)
    device = query_vectors.device
    capped = CappedVectors(query_vectors, caps)
    best = [_TopK(len(query_ids), min(top_k, len(document_ids)), device) for _ in caps]

    for start, end in chunks(len(document_ids), chunk_size, "documents"):
        vectors = encode(model.encode_document, [corpus[doc] for doc in document_ids[start:end]], batch_size)
        rows = torch.arange(start, end, device=device).expand(len(query_ids), -1)

        for index, documents in capped.documents(vectors):
            best[index].merge(capped.queries[index] @ documents.T, rows)

    result: dict[str, Any] = {"queries": len(query_ids), "documents": len(document_ids), "dimensions": capped.dimension}
    result["caps"], result["per_query"] = {}, {}

    for index, top in enumerate(best):
        per_query = {
            query_id: retrieval_metrics([document_ids[row] for row in ranked], qrels[query_id], k=k, depth=top_k)
            for query_id, ranked in zip(query_ids, top.rows.cpu().tolist(), strict=True)
        }
        result["caps"][capped.label(index)] = mean_metrics(per_query) | capped.summary(index)
        result["per_query"][capped.label(index)] = per_query

    return result
