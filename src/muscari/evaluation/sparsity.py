"""Running sparsity of encoded vectors and the averages reported next to every metric."""

from __future__ import annotations

from collections.abc import Mapping

import torch


class Sparsity:
    """Running number of active dimensions per text and share of texts per dimension."""

    def __init__(self, dimension: int) -> None:
        self.texts = 0
        self.active = 0.0
        self.presence = torch.zeros(dimension, dtype=torch.float64)

    def add(self, vectors: torch.Tensor) -> None:
        active = (vectors > 0).float()

        self.texts += int(vectors.shape[0])
        self.active += float(active.sum().item())
        self.presence += active.sum(dim=0).cpu().double()

    @property
    def l0(self) -> float:
        return self.active / max(self.texts, 1)

    @property
    def share(self) -> torch.Tensor:
        return self.presence / max(self.texts, 1)


def sparsity_summary(queries: Sparsity, documents: Sparsity) -> dict[str, float]:
    """Active dimensions per query and per document, and the FLOPS of scoring one against the other.

    The keys are those of the sparse evaluators of Sentence Transformers (``query_active_dims``,
    ``avg_flops``), with ``document`` where they say ``corpus``, as everywhere in muscari.
    """
    return {
        "query_active_dims": queries.l0,
        "document_active_dims": documents.l0,
        "avg_flops": float((queries.share * documents.share).sum()),
    }


def mean_metrics(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Mean over the queries of every metric."""
    metrics = next(iter(per_query.values())).keys()
    return {metric: sum(values[metric] for values in per_query.values()) / len(per_query) for metric in metrics}
