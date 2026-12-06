"""Leave latents out of a pooled collection, and what they cost while they are in.

A latent that is active in nearly every text adds about the same to every score, so it ranks
nothing, and its posting list is as long as the collection. Masking removes it from the vectors
of queries and documents alike, which is what ``masked_latents`` does in an SAE head.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch

from .collection import PooledCollection
from .pooling import PooledText


def _frequency(vectors: Iterable[PooledText], count: int, num_latents: int) -> torch.Tensor:
    """Per latent, the share of ``vectors`` in which it is active."""
    active = torch.zeros(num_latents, dtype=torch.float64)
    for vector in vectors:
        active[vector.indices] += 1

    return active / count


def text_frequencies(collection: PooledCollection) -> tuple[torch.Tensor, torch.Tensor]:
    """Per latent, the share of the queries and the share of the documents in which it is active."""
    queries, documents = collection.queries.values(), collection.documents.values()

    return (
        _frequency(queries, len(collection.queries), collection.num_latents),
        _frequency(documents, len(collection.documents), collection.num_latents),
    )


def flops(collection: PooledCollection) -> float:
    """The sum over latents of ``P(active in a query) * P(active in a document)``.

    It is the expected number of multiplications when one query is scored against one document
    through an inverted index, measured on the queries and documents of this collection.
    """
    queries, documents = text_frequencies(collection)

    return float(queries @ documents)


def masked_record(collection: PooledCollection, latents: Sequence[int]) -> list[dict[str, Any]]:
    """For each latent about to be masked: how often it is active, and its share of ``avg_flops``."""
    queries, documents = text_frequencies(collection)

    return [
        {
            "latent": int(latent),
            "query_frequency": float(queries[latent]),
            "document_frequency": float(documents[latent]),
            "avg_flops": float(queries[latent] * documents[latent]),
        }
        for latent in sorted(set(latents))
    ]


def _without(vector: PooledText, masked: torch.Tensor) -> PooledText:
    keep = ~torch.isin(vector.indices, masked)
    sums = None if vector.sums is None else vector.sums[keep]

    return PooledText(vector.indices[keep], vector.values[keep], vector.embeddings, sums)


def without(collection: PooledCollection, latents: Sequence[int]) -> PooledCollection:
    """A collection in which ``latents`` are active in no query and no document.

    The sentence embeddings are kept as they are: masking changes what is indexed, not what the
    SAE reconstructs.

    Raises:
        ValueError: if a latent is outside the SAE.
    """
    outside = [latent for latent in latents if not 0 <= latent < collection.num_latents]
    if outside:
        raise ValueError(f"The SAE has {collection.num_latents} latents; cannot mask {outside}.")

    if not latents:
        return collection

    masked = torch.tensor(sorted(set(latents)), dtype=torch.long)

    return PooledCollection(
        queries={text: _without(vector, masked) for text, vector in collection.queries.items()},
        documents={text: _without(vector, masked) for text, vector in collection.documents.items()},
        num_latents=collection.num_latents,
    )
