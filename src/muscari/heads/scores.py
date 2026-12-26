"""Per-token scores of vocabulary entries, before the ReLU of a vocabulary head."""

from __future__ import annotations

import torch


def token_scores(logits: torch.Tensor, *, shift: float = 0.0) -> torch.Tensor:
    """Scores ``(tokens, vocabulary)`` whose positive part a vocabulary head pools: ``logits - shift``.

    SPLADE thresholds the logits of the masked-language-model head at zero (``shift=0``); SPARSEUP
    (arXiv 2611.09680) at one constant for all tokens.
    """
    return logits - shift
