"""Rerank each query's own candidates by the dot product of the sparse vectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from ..analysis.probe import RerankingExample, ranking_metrics
from ..training.caps import FULL, Cap
from .capped import CappedVectors
from .encoding import chunks, encode
from .sparsity import mean_metrics


class _Pairs:
    """Every ranked ``(query, document)`` pair, sorted by document so that each chunk owns a slice."""

    def __init__(self, examples: Sequence[RerankingExample], queries: list[str], documents: list[str]) -> None:
        query_row = {query: row for row, query in enumerate(queries)}
        document_row = {document: row for row, document in enumerate(documents)}

        self.query = torch.tensor([query_row[example.query] for example in examples for _ in example.documents])
        self.document = torch.tensor([document_row[document] for example in examples for document in example.documents])
        self.order = self.document.argsort(stable=True)
        self.sorted_document = self.document[self.order]

    def in_chunk(self, start: int, end: int) -> torch.Tensor:
        """Positions of the pairs whose document lies in ``[start, end)``."""
        low, high = (int(i) for i in torch.searchsorted(self.sorted_document, torch.tensor([start, end])))
        return self.order[low:high]


def _score_chunk(scores: torch.Tensor, pairs: _Pairs, capped: CappedVectors, vectors: torch.Tensor, start: int) -> None:
    """Score the pairs whose documents are ``vectors``, which start at document ``start``."""
    slots = pairs.in_chunk(start, start + vectors.shape[0])
    local = (pairs.document[slots] - start).to(vectors.device)
    owners = pairs.query[slots].to(vectors.device)
    pairs_per_step = max(1, 2**24 // capped.dimension)

    for index, documents in capped.documents(vectors):
        queries = capped.queries[index]

        for first in range(0, slots.shape[0], pairs_per_step):
            part = slice(first, first + pairs_per_step)
            products = (documents[local[part]] * queries[owners[part]]).sum(dim=1)
            scores[index, slots[part]] = products.cpu().double()


def _per_query(
    examples: Sequence[RerankingExample],
    scores: torch.Tensor,
    shuffles: Sequence[torch.Tensor],
    k: int,
) -> dict[str, dict[str, float]]:
    """Metrics of every query from its candidates' scores, in shuffled order to break ties."""
    per_query: dict[str, dict[str, float]] = {}
    offset = 0

    for position, (example, shuffle) in enumerate(zip(examples, shuffles, strict=True)):
        candidate_scores = scores[offset : offset + len(example.documents)]
        offset += len(example.documents)

        labels = torch.tensor(example.labels)
        query_id = example.query_id if example.query_id is not None else str(position)
        per_query[query_id] = ranking_metrics(candidate_scores[shuffle], labels[shuffle], k)

    return per_query


@torch.no_grad()
def rerank(
    model: SparseEncoder,
    examples: Sequence[RerankingExample],
    *,
    caps: Sequence[Cap] = (FULL,),
    batch_size: int = 32,
    chunk_size: int = 256,
    seed: int = 42,
    k: int = 10,
) -> dict[str, Any]:
    """nDCG@k and MRR@k of ranking each query's candidates, for each pair of caps.

    Each distinct document is encoded once. The query vectors stay on the model's device and the
    documents are encoded ``chunk_size`` at a time; only the (query, candidate) pairs that are ranked
    are scored, so a vocabulary-sized output, which can be nearly dense before training, is
    never held for the whole collection and no sparse tensor is built on the accelerator, whose
    sparse support varies (Apple MPS).

    Candidates are shuffled with ``seed`` before ranking, as ``muscari probe-sae`` does, so an
    untrained SAE head gives that command's ``sparse.plain`` on the same queries, up to float32
    rounding of the scores.
    """
    queries = list(dict.fromkeys(example.query for example in examples))
    documents = list(dict.fromkeys(document for example in examples for document in example.documents))
    pairs = _Pairs(examples, queries, documents)

    capped = CappedVectors(encode(model.encode_query, queries, batch_size), caps)
    scores = torch.empty(len(caps), pairs.query.shape[0], dtype=torch.float64)
    for start, end in chunks(len(documents), chunk_size, "documents"):
        vectors = encode(model.encode_document, documents[start:end], batch_size)
        _score_chunk(scores, pairs, capped, vectors, start)

    generator = torch.Generator().manual_seed(seed)
    shuffles = [torch.randperm(len(example.documents), generator=generator) for example in examples]
    result: dict[str, Any] = {"queries": len(examples), "documents": len(documents), "dimensions": capped.dimension}
    result["caps"], result["per_query"] = {}, {}

    for index in range(len(caps)):
        per_query = _per_query(examples, scores[index], shuffles, k)
        result["caps"][capped.label(index)] = mean_metrics(per_query) | capped.summary(index)
        result["per_query"][capped.label(index)] = per_query

    return result
