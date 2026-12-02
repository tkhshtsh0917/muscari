"""Settings of the reranking probe."""

from __future__ import annotations

from dataclasses import dataclass

# Weights of the dense score in the weighted fusion of the reranking probe.
HYBRID_DENSE_WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class BM25Settings:
    """The BM25 over summed activations that the probe reports, as ``LatentTermBM25`` defines it."""

    k1: float = 8.0
    b: float = 0.7
    transform: str = "sqrt"
    idf_form: str = "lucene"
