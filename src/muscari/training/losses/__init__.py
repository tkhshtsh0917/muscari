"""Losses that Sentence Transformers' sparse encoder does not have.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from .contrastive import ContrastiveWithDistillation
from .matryoshka import MatryoshkaCaps
from .penalties import L1Regularizer, TokenPenalty
from .splade import LoadBalancedSpladeLoss

__all__ = [
    "ContrastiveWithDistillation",
    "L1Regularizer",
    "LoadBalancedSpladeLoss",
    "MatryoshkaCaps",
    "TokenPenalty",
]
