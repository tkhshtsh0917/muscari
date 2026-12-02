"""Score, fuse and measure the ranking of one query's candidates."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .pooling import PooledText


def ranking_metrics(scores: torch.Tensor, labels: torch.Tensor, k: int = 10) -> dict[str, float]:
    """nDCG@k and MRR@k of one query with binary ``labels``, ranking by descending ``scores``.

    Candidates with equal scores keep their input order, so shuffle them first if that order
    could carry information. The ideal ranking for nDCG puts every relevant candidate first.

    Raises:
        ValueError: if no candidate is relevant.
    """
    relevant = int(labels.sum())
    if relevant == 0:
        raise ValueError("The query has no relevant candidate.")

    top = labels[scores.argsort(descending=True, stable=True)[:k]].double()
    discounts = 1.0 / torch.log2(torch.arange(2, top.shape[0] + 2).double())
    ideal = discounts[: min(relevant, k)].sum()
    hits = top.nonzero()

    return {
        f"ndcg@{k}": float((top * discounts).sum() / ideal),
        f"mrr@{k}": 1.0 / (int(hits[0]) + 1) if hits.numel() else 0.0,
    }


def sparse_scores(query: PooledText, documents: Sequence[PooledText], weights: torch.Tensor) -> torch.Tensor:
    """Dot products of the query's sparse vector with each document's, with one weight per latent."""
    dense_query = torch.zeros(weights.shape[0], dtype=torch.float64)
    dense_query[query.indices] = query.values.double()
    dense_query *= weights

    lengths = torch.tensor([document.indices.shape[0] for document in documents])
    owner = torch.repeat_interleave(torch.arange(len(documents)), lengths)
    latents = torch.cat([document.indices for document in documents])
    values = torch.cat([document.values for document in documents])

    products = dense_query[latents] * values
    return torch.zeros(len(documents), dtype=torch.float64).index_add_(0, owner, products)


def _standardise(scores: torch.Tensor) -> torch.Tensor:
    scores = scores.double()
    spread = scores.std() if scores.numel() > 1 else torch.tensor(0.0)

    return (scores - scores.mean()) / spread if spread > 0 else torch.zeros_like(scores)


def fuse_scores(dense: torch.Tensor, sparse: torch.Tensor, dense_weight: float) -> torch.Tensor:
    """``dense_weight * z(dense) + (1 - dense_weight) * z(sparse)`` over one query's candidates.

    ``z`` standardises a score list to zero mean and unit variance among the candidates, so the
    two scales become comparable; a constant list contributes nothing. The standardisation
    needs all candidates of the query, as in reranking.
    """
    return dense_weight * _standardise(dense) + (1.0 - dense_weight) * _standardise(sparse)


def reciprocal_rank_fusion(score_lists: Sequence[torch.Tensor], constant: float = 60.0) -> torch.Tensor:
    """Sum over the lists of ``1 / (constant + rank)``, with rank 1 for the highest score.

    Reciprocal rank fusion (Cormack et al., 2009) uses only the ranks, so it has nothing to
    tune; 60 is the constant of that paper. Equal scores keep their input order.
    """
    fused = torch.zeros(score_lists[0].shape[0], dtype=torch.float64)

    for scores in score_lists:
        ranks = torch.empty_like(fused)
        ranks[scores.argsort(descending=True, stable=True)] = torch.arange(1, fused.shape[0] + 1).double()
        fused += 1.0 / (constant + ranks)

    return fused
