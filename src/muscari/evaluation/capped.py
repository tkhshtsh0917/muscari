"""Query and document vectors under every cap of an evaluation, with their sparsity."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch

from ..training.caps import Cap, cap_label, keep_largest
from .sparsity import Sparsity, sparsity_summary


class CappedVectors:
    """The queries capped once per cap, and the sparsity of every capped side seen so far.

    Args:
        query_vectors: ``(queries, dimension)`` dense vectors of all queries.
        caps: the ``(query, document)`` caps to evaluate.
    """

    def __init__(self, query_vectors: torch.Tensor, caps: Sequence[Cap]) -> None:
        self.caps = list(caps)
        self.dimension = int(query_vectors.shape[1])
        self.queries = [keep_largest(query_vectors, cap[0]) for cap in caps]

        self.query_sparsity = [Sparsity(self.dimension) for _ in caps]
        self.document_sparsity = [Sparsity(self.dimension) for _ in caps]
        for sparsity, vectors in zip(self.query_sparsity, self.queries, strict=True):
            sparsity.add(vectors)

    def documents(self, vectors: torch.Tensor) -> Iterator[tuple[int, torch.Tensor]]:
        """``(cap index, capped vectors)`` for each cap, counting their sparsity."""
        for index, cap in enumerate(self.caps):
            capped = keep_largest(vectors, cap[1])
            self.document_sparsity[index].add(capped)
            yield index, capped

    def label(self, index: int) -> str:
        return cap_label(self.caps[index])

    def summary(self, index: int) -> dict[str, float]:
        return sparsity_summary(self.query_sparsity[index], self.document_sparsity[index])
