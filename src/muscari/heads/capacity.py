"""A cap on the share of texts a vocabulary entry appears in, held by one bias per entry.

A posting list is as long as the number of texts that carry its entry, and the cost of a query
grows with the lists it reads. The FLOPS regulariser asks for short lists with a penalty in the
loss. ``TermCapacity`` states the limit itself: an entry should appear in at most ``capacity`` of
the texts. It keeps a running share of the texts that carry each entry, and a bias that the head
subtracts from the entry's scores,

    bias_j <- max(0, bias_j + rate * (n / window) * log(share_j / capacity)),

for every forward pass over ``n`` texts in training. The bias of an entry over its capacity grows
until the entry is back at the limit, and the bias of any other entry returns to zero. This is
dual ascent on one inequality per entry; an entry under its capacity is never raised.

The texts are all those the head encodes in training, queries and documents together, and a
vocabulary head counts only passes that build a graph, so that GradCache's first pass without
gradients is not counted twice. The cap is this project's own and experimental; the design
guide reports the small runs made with it.
"""

from __future__ import annotations

import math

import torch
from torch import nn

SHARE_FLOOR = 1e-6


class TermCapacity(nn.Module):
    """Running shares and biases of ``size`` entries; both are saved with the module.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    Args:
        size: number of entries.
        capacity: largest share of the texts an entry should appear in, in (0, 1).
        rate: growth of the bias per ``window`` texts and per unit of ``log(share / capacity)``.
        window: number of texts the running share remembers.
    """

    share: torch.Tensor
    bias: torch.Tensor

    def __init__(self, size: int, capacity: float, rate: float = 0.25, window: int = 2000) -> None:
        super().__init__()
        if not 0 < capacity < 1:
            raise ValueError("capacity must be between 0 and 1.")
        if rate <= 0 or window <= 0:
            raise ValueError("rate and window must be positive.")

        self.capacity = float(capacity)
        self.rate = float(rate)
        self.window = int(window)
        self.register_buffer("share", torch.zeros(size))
        self.register_buffer("bias", torch.zeros(size))

    @torch.no_grad()
    def observe(self, pooled: torch.Tensor) -> None:
        """Take in the pooled vectors ``(texts, size)`` of one forward pass and move the biases."""
        texts = pooled.shape[0]
        if texts == 0:
            return

        seen = (pooled > 0).float().mean(dim=0).to(self.share.device)
        keep = math.exp(-texts / self.window)
        self.share.mul_(keep).add_(seen, alpha=1 - keep)

        excess = torch.log(self.share.clamp_min(SHARE_FLOOR) / self.capacity)
        self.bias.add_(excess, alpha=self.rate * texts / self.window).clamp_(min=0)
