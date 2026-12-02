"""Pool every distinct query and document of a reranking set once, and the statistics over them."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch

from ...encoding import EncoderActivationSource
from ...sae import ExportedSAE
from ..latent_terms import LatentTermBM25
from .examples import RerankingExample
from .pooling import PooledText, pool_texts


def summed(vector: PooledText) -> tuple[torch.Tensor, torch.Tensor]:
    """The active latents of ``vector`` with their summed activations, as BM25 reads them."""
    if vector.sums is None:
        raise ValueError("The pooled texts carry no summed activations.")

    return vector.indices, vector.sums


@dataclass
class PooledCollection:
    """Pooled queries and documents, keyed by their text, and the latent weights over the documents.

    ``weights`` maps ``plain`` to ones and ``idf`` to ``ln(1 + (N - df + 0.5) / (df + 0.5))``.
    """

    queries: dict[str, PooledText]
    documents: dict[str, PooledText]
    num_latents: int
    weights: dict[str, torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        document_frequency = torch.zeros(self.num_latents, dtype=torch.float64)
        for vector in self.documents.values():
            document_frequency[vector.indices] += 1

        n_documents = len(self.documents)
        self.weights = {
            "plain": torch.ones(self.num_latents, dtype=torch.float64),
            "idf": torch.log1p((n_documents - document_frequency + 0.5) / (document_frequency + 0.5)),
        }

    def bm25(self, *, k1: float, b: float, transform: str, idf_form: str) -> LatentTermBM25:
        """BM25 over the summed activations of the documents, as ``LatentTermBM25`` defines it."""
        documents = [summed(vector) for vector in self.documents.values()]
        return LatentTermBM25(documents, self.num_latents, k1=k1, b=b, transform=transform, idf_form=idf_form)

    def mean_l0(self) -> dict[str, float]:
        """Mean number of active latents of a query and of a document."""
        return {
            "query": _mean_l0(self.queries.values(), len(self.queries)),
            "document": _mean_l0(self.documents.values(), len(self.documents)),
        }


def _mean_l0(vectors: Iterable[PooledText], count: int) -> float:
    return sum(vector.indices.shape[0] for vector in vectors) / count


def pool_collection(
    source: EncoderActivationSource,
    sae: ExportedSAE,
    examples: Sequence[RerankingExample],
    query_kind: str,
    document_kind: str,
) -> PooledCollection:
    """Pool the distinct queries and documents of ``examples``, each once."""
    queries = list(dict.fromkeys(example.query for example in examples))
    documents = list(dict.fromkeys(document for example in examples for document in example.documents))

    return PooledCollection(
        queries=dict(zip(queries, pool_texts(source, sae, query_kind, queries), strict=True)),
        documents=dict(zip(documents, pool_texts(source, sae, document_kind, documents), strict=True)),
        num_latents=sae.num_latents,
    )
