"""``SpladeLoss`` with the load-balance term of an SAE head.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.losses import SpladeLoss


class LoadBalancedSpladeLoss(SpladeLoss):
    """``SpladeLoss`` plus the load-balance term of an SAE head, which spreads tokens over the latents.

    The term comes from the head (see ``muscari.heads.SAEPooling``): one value per forward of
    the model, averaged here and multiplied by ``load_balance_weight``. SlideOn uses it with
    weight 0.01 next to FLOPS weights of 0.01 on both sides. The other arguments are those of
    ``SpladeLoss``; the regulariser weight schedule of Sentence Transformers does not touch
    this weight, as in SlideOn, whose ramp covers FLOPS only.

    It cannot be combined with ``CachedSpladeLoss``: GradCache computes the loss from stored
    vectors, and this term needs the graph of the head's own forward pass.

    Raises:
        ValueError: if the last module of the model does not provide the term.
    """

    def __init__(self, model: SparseEncoder, loss: torch.nn.Module, *, load_balance_weight: float, **kwargs: Any):
        super().__init__(model, loss, **kwargs)
        if not hasattr(model[-1], "balance_terms"):
            raise ValueError("The last module of the model must be an SAE head that provides load-balance terms.")
        if load_balance_weight < 0:
            raise ValueError("load_balance_weight must not be negative.")

        self.load_balance_weight = load_balance_weight

    def forward(self, sentence_features: Any, labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        head: Any = self.model[-1]
        head.balance_terms = []
        try:
            losses: dict[str, torch.Tensor] = super().forward(sentence_features, labels)
            terms = head.balance_terms
        finally:
            head.balance_terms = None

        if terms:
            losses["load_balance_loss"] = self.load_balance_weight * torch.stack(terms).mean()

        return losses

    def get_config_dict(self) -> dict[str, Any]:
        return {**super().get_config_dict(), "load_balance_weight": self.load_balance_weight}
