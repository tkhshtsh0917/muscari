"""Rerank with a frozen encoder and an SAE before any retrieval training."""

from .examples import RerankingExample, group_reranking_rows
from .pooling import VARIANTS, PooledText, pool_texts
from .report import probe_reranking
from .scoring import fuse_scores, ranking_metrics, reciprocal_rank_fusion, sparse_scores
from .settings import HYBRID_DENSE_WEIGHTS, BM25Settings

__all__ = [
    "HYBRID_DENSE_WEIGHTS",
    "VARIANTS",
    "BM25Settings",
    "PooledText",
    "RerankingExample",
    "fuse_scores",
    "group_reranking_rows",
    "pool_texts",
    "probe_reranking",
    "ranking_metrics",
    "reciprocal_rank_fusion",
    "sparse_scores",
]
