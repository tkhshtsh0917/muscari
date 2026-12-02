"""The metrics ``train-sae`` and ``eval-sae`` report for an exported SAE on collected texts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..analysis import evaluate_texts
from ..encoding import EncodedText, group_by_kind
from ..sae import ExportedSAE, evaluate_sae


def default_eval_tokens(num_latents: int) -> int:
    """Enough tokens for rare latents to show up: at least 32 per latent, and at least 200,000."""
    return max(200_000, 32 * num_latents)


def evaluate_by_kind(sae: ExportedSAE, texts: Sequence[EncodedText]) -> dict[str, Any]:
    """Evaluate per token, overall and per kind of text (queries, documents), and per pooled text.

    The per-kind entries carry the group's own FVU, measured around the group's own mean, and
    its share of the evaluated tokens. ``text_level`` holds the result of ``evaluate_texts``.
    """
    groups = group_by_kind(texts)
    total = sum(group.shape[0] for group in groups.values())
    metrics: dict[str, Any] = dict(evaluate_sae(sae, torch.cat(list(groups.values()))))

    metrics["by_kind"] = {}
    for kind, group in groups.items():
        group_metrics = evaluate_sae(sae, group)
        metrics["by_kind"][kind] = {
            "tokens": group.shape[0],
            "token_share": group.shape[0] / total,
            "fvu": group_metrics["fvu"],
            "l0": group_metrics["l0"],
        }

    metrics["text_level"] = evaluate_texts(sae, texts)
    return metrics
