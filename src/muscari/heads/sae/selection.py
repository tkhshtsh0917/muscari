"""Select the active latents of the content tokens, chunk by chunk, and the load-balance term."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ...sae import sparse_topk


def select_topk(
    chunk: torch.Tensor,
    rows: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keys ``row * num_latents + latent``, values before ReLU, and latents of the ``k`` largest per token."""
    selected, latents = sparse_topk(chunk, weight, bias, k)
    keys = (rows.unsqueeze(1) * weight.shape[0] + latents).reshape(-1)

    return keys, selected.reshape(-1), latents


def select_above(
    chunk: torch.Tensor,
    rows: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    threshold: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keys, values and latents of every pre-activation above its latent's threshold (JumpReLU)."""
    pre = F.linear(chunk, weight, bias)
    tokens, latents = (pre > threshold).nonzero(as_tuple=True)

    return rows[tokens] * weight.shape[0] + latents, pre[tokens, latents], latents


class LoadBalance:
    """Accumulates SlideOn's load-balance term over the chunks of one forward pass.

    ``probability`` sums the softmax of the pre-activations over the tokens, recomputed in the
    backward pass instead of stored; ``usage`` counts the kept entries per latent.
    """

    def __init__(self, num_latents: int, like: torch.Tensor, probability_of: Callable[[torch.Tensor], torch.Tensor]):
        self.num_latents = num_latents
        self.probability_of = probability_of
        self.probability = like.new_zeros(num_latents)
        self.usage = like.new_zeros(num_latents)

    def add(self, chunk: torch.Tensor, latents: torch.Tensor) -> None:
        self.probability = self.probability + checkpoint(self.probability_of, chunk, use_reentrant=False)
        self.usage = self.usage + torch.bincount(latents.reshape(-1), minlength=self.num_latents)

    def term(self, n_tokens: int) -> torch.Tensor:
        """``num_latents * sum_j usage_j * probability_j``, with both as shares."""
        share = self.usage / self.usage.sum().clamp_min(1)
        return self.num_latents * (share * self.probability / n_tokens).sum()
