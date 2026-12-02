"""How a contrastive loss and a teacher's scores behave at several scales and temperatures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from sentence_transformers.sparse_encoder import SparseEncoder

from .vectors import encode_side

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _per_scale(batches: Sequence[torch.Tensor], scales: Sequence[float], pairs: int) -> dict[str, dict[str, float]]:
    """Mean loss and mean probability of the positive at every scale of the scores."""
    per_scale: dict[str, dict[str, float]] = {}

    for scale in scales:
        loss, probability = 0.0, 0.0
        for scores in batches:
            target = torch.arange(scores.shape[0])
            loss += float(F.cross_entropy(scores * scale, target, reduction="sum"))
            probability += float(torch.softmax(scores * scale, dim=1).diagonal().sum())

        per_scale[str(scale)] = {"loss": loss / pairs, "positive_probability": probability / pairs}

    return per_scale


@torch.no_grad()
def contrastive_report(
    model: SparseEncoder,
    queries: Sequence[str],
    positives: Sequence[str],
    *,
    scales: Sequence[float] = (1.0, 0.5, 0.2, 0.1, 0.05),
    batch_size: int = 16,
    encode_batch_size: int = 16,
) -> dict[str, Any]:
    """The in-batch contrastive loss of ``(query, positive)`` pairs at several scales of the scores.

    The pairs are cut into consecutive batches of ``batch_size``; within a batch the positives of
    the other queries are the negatives, as in the training loss. For every scale the report
    gives the mean loss and the mean probability the softmax puts on the positive. A loss far
    above ``chance_loss`` (the logarithm of the batch size) means the softmax is saturated on
    wrong documents, which a smaller scale relieves; ``accuracy``, the share of queries whose
    positive scores highest, does not depend on the scale.
    """
    if len(queries) != len(positives):
        raise ValueError("contrastive_report needs one positive per query.")
    if len(queries) < 2:
        raise ValueError("contrastive_report needs at least two pairs.")

    query_vectors = encode_side(model, queries, "query", encode_batch_size)
    document_vectors = encode_side(model, positives, "document", encode_batch_size)
    batches = [
        query_vectors[start : start + batch_size] @ document_vectors[start : start + batch_size].T
        for start in range(0, len(queries), batch_size)
    ]
    batches = [scores for scores in batches if scores.shape[0] > 1]

    positive_scores = torch.cat([scores.diagonal() for scores in batches])
    negative_scores = torch.cat([scores[~torch.eye(scores.shape[0], dtype=torch.bool)] for scores in batches])
    pairs = int(positive_scores.shape[0])
    correct = sum(int((scores.argmax(dim=1) == torch.arange(scores.shape[0])).sum()) for scores in batches)

    return {
        "pairs": pairs,
        "batch_size": batch_size,
        "chance_loss": math.log(batch_size),
        "accuracy": correct / pairs,
        "positive_score_mean": float(positive_scores.mean()),
        "negative_score_mean": float(negative_scores.mean()),
        "negative_score_std": float(negative_scores.std()) if negative_scores.numel() > 1 else 0.0,
        "scales": _per_scale(batches, scales, pairs),
    }


def _per_temperature(scores: torch.Tensor, temperatures: Sequence[float]) -> dict[str, dict[str, float]]:
    """What the softmax of ``scores`` divided by each temperature looks like."""
    per_temperature: dict[str, dict[str, float]] = {}

    for temperature in temperatures:
        distribution = torch.softmax(scores / temperature, dim=1)
        entropy = -(distribution * torch.log(distribution.clamp_min(1e-300))).sum(dim=1)
        per_temperature[str(temperature)] = {
            "positive_probability": float(distribution[:, 0].mean()),
            "entropy": float(entropy.mean()),
            "nearly_one_hot": float((distribution[:, 0] > 0.99).double().mean()),
        }

    return per_temperature


def teacher_report(
    positive_scores: Sequence[float] | torch.Tensor,
    negative_scores: Sequence[Sequence[float]] | torch.Tensor,
    *,
    temperatures: Sequence[float] = (0.5, 1.0, 2.0, 5.0),
    probabilities: bool = False,
    epsilon: float = 1e-4,
) -> dict[str, Any]:
    """How spread a teacher's scores of each query's positive and negatives are.

    ``negative_scores`` has one row per query with the same number of negatives. With
    ``probabilities`` the scores are turned into logits first, clamped to
    ``[epsilon, 1 - epsilon]``. ``margin`` is the positive's score minus the best negative's;
    ``positive_not_first`` is the share of queries where a negative scores at least as high.
    For every temperature the report gives what the softmax of the scores divided by it looks
    like: the mean probability of the positive, the mean entropy, and the share of queries where
    the positive gets more than 0.99, for which the distillation target is close to the hard
    label the contrastive loss already uses.
    """
    positive = torch.as_tensor(positive_scores, dtype=torch.float64).reshape(-1)
    negative = torch.as_tensor(negative_scores, dtype=torch.float64)
    if negative.ndim != 2 or negative.shape[0] != positive.shape[0] or negative.shape[1] == 0:
        raise ValueError("teacher_report needs a (queries, negatives) table of negative scores, one row per positive.")

    if probabilities:
        positive, negative = (torch.logit(scores.clamp(epsilon, 1 - epsilon)) for scores in (positive, negative))
    scores = torch.cat([positive.unsqueeze(1), negative], dim=1)
    margin = positive - negative.max(dim=1).values

    return {
        "queries": int(positive.shape[0]),
        "negatives": int(negative.shape[1]),
        "scores_are_logits_of_probabilities": probabilities,
        "positive_mean": float(positive.mean()),
        "negative_mean": float(negative.mean()),
        "margin_quantiles": {str(q): float(torch.quantile(margin, q)) for q in QUANTILES},
        "positive_not_first": float((margin <= 0).double().mean()),
        "max_entropy": math.log(scores.shape[1]),
        "temperatures": _per_temperature(scores, temperatures),
    }
