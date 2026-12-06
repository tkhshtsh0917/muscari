"""The result ``probe_reranking`` returns, built from the tallied rankings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch

from ..latent_terms import LatentTermBM25
from .collection import PooledCollection
from .examples import RerankingExample
from .masking import flops
from .pooling import VARIANTS, PooledText
from .settings import HYBRID_DENSE_WEIGHTS, BM25Settings
from .tally import Tally


def _cosine(vectors: Iterable[PooledText]) -> dict[str, float]:
    """Mean, 5th percentile and minimum of the similarity between original and spliced embeddings."""
    values = [float(torch.cosine_similarity(v.embeddings[0], v.embeddings[1], dim=0)) for v in vectors]
    ordered = torch.tensor(sorted(values), dtype=torch.float64)

    return {"mean": float(ordered.mean()), "p05": float(ordered.quantile(0.05)), "min": float(ordered[0])}


def _sparse_result(tally: Tally, collection: PooledCollection, bm25: LatentTermBM25, settings: BM25Settings) -> Any:
    baselines = {"over_plain": "plain", "over_idf": "idf", "over_dense": "original"}

    return {
        "plain": tally.totals("plain"),
        "idf": tally.totals("idf"),
        "bm25": {
            **tally.with_gains("bm25", baselines),
            "k1": settings.k1,
            "b": settings.b,
            "transform": settings.transform,
            "idf": settings.idf_form,
            "majority_latents": bm25.majority_latents,
        },
        "sum_dot": tally.totals("sum_dot"),
        # The keys of the sparse evaluators of Sentence Transformers, as in eval-retriever.
        "query_active_dims": collection.mean_l0()["query"],
        "document_active_dims": collection.mean_l0()["document"],
        "avg_flops": flops(collection),
    }


def result(
    examples: Sequence[RerankingExample],
    collection: PooledCollection,
    bm25: LatentTermBM25,
    tally: Tally,
    settings: BM25Settings,
) -> dict[str, Any]:
    return {
        "queries": len(examples),
        "documents": len(collection.documents),
        "candidates_per_query": sum(len(example.documents) for example in examples) / len(examples),
        "relevant_per_query": sum(sum(example.labels) for example in examples) / len(examples),
        "dense": {
            **{variant: tally.totals(variant) for variant in VARIANTS},
            "recovered": tally.recovered(),
            "cosine": {
                "query": _cosine(collection.queries.values()),
                "document": _cosine(collection.documents.values()),
            },
        },
        "hybrid": {
            "rrf": tally.hybrid("rrf"),
            "weighted": {str(weight): tally.hybrid(f"weighted-{weight}") for weight in HYBRID_DENSE_WEIGHTS},
        },
        "sparse": _sparse_result(tally, collection, bm25, settings),
    }
