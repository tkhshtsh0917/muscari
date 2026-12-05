"""Penalties on the weights of sparse vectors: chosen dimensions, and L1.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from .base import as_loss_dict, require_base_loss


class TokenPenalty(torch.nn.Module):
    """A loss plus the weights that the vectors give to chosen dimensions, as a penalty.

    The penalty is ``weight * factor`` times the sum, over the queries and documents of the
    batch, of their weights in ``dimensions``. It is the noise-token loss of YAST, the trainer
    of the Japanese SPLADE models of hotchpotch, which uses the weight 1 for a list of
    punctuation and symbols and the classifier, separator and unknown tokens, and raises it
    like its query regulariser; ``WeightWarmup(penalty, "factor", ...)`` does that here. The
    author reports that the listed tokens then almost disappear from the vectors and that
    training becomes steadier. ``VocabularyPooling(masked_tokens=...)`` removes dimensions
    outright instead.

    It wraps the base loss of ``SpladeLoss`` or ``CachedSpladeLoss`` and is itself one.
    """

    def __init__(self, loss: torch.nn.Module, dimensions: Sequence[int], weight: float = 1.0) -> None:
        super().__init__()
        require_base_loss(loss)
        if not dimensions or weight < 0:
            raise ValueError("At least one dimension and a non-negative weight are needed.")

        self.loss = loss
        self.weight = weight
        self.factor = 1.0
        self.dimensions: torch.Tensor
        self.register_buffer("dimensions", torch.tensor(sorted({int(d) for d in dimensions}), dtype=torch.long))

    def compute_loss_from_embeddings(
        self, embeddings: list[torch.Tensor], labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        inner: Any = self.loss
        losses = as_loss_dict(inner.compute_loss_from_embeddings(embeddings, labels))

        index = self.dimensions.to(embeddings[0].device)
        penalty = torch.stack([column.index_select(1, index).sum() for column in embeddings]).sum()

        losses["token_penalty_loss"] = self.weight * self.factor * penalty
        return losses

    def forward(self, sentence_features: Any, labels: Any = None) -> torch.Tensor:
        raise AttributeError("TokenPenalty is the base loss of SpladeLoss; do not call it alone.")

    def get_config_dict(self) -> dict[str, Any]:
        return {"weight": self.weight, "dimensions": int(self.dimensions.numel()), "loss": type(self.loss).__name__}


class L1Regularizer(torch.nn.Module):
    """The mean over the batch of the sum of a vector's weights, as a regulariser for ``SpladeLoss``.

    FLOPS penalises dimensions that many texts use; L1 penalises every weight alike, which
    acts on the number of terms of each vector. Lassance and Clinchant ("An Efficiency Study
    for SPLADE Models", 2022) use L1 on the queries and FLOPS on the documents to make queries
    short; YAST has the same default, and its first Japanese SPLADE model uses L1 on both sides.
    Pass it as ``query_regularizer`` or ``document_regularizer`` of ``SpladeLoss`` or
    ``CachedSpladeLoss``. The weights are not negative after ReLU, so no absolute value is lost
    by summing; it is taken anyway.

    ``threshold`` sets to zero the sum of a vector with at most this many non-zero weights, as
    ``FlopsLoss`` of Sentence Transformers does with its own: a short vector is not pushed to
    become shorter, and it still counts in the mean over the batch. The two take ``model`` and
    ``threshold`` alike.
    """

    def __init__(self, model: SparseEncoder, threshold: float | None = None) -> None:
        super().__init__()
        self.model = model
        self.threshold = threshold

    def compute_loss_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        sums = embeddings.abs().sum(dim=1)
        if self.threshold is not None:
            sums = sums * ((embeddings != 0).sum(dim=1) > self.threshold).float()
        return sums.mean()

    def forward(self, sentence_features: Any, labels: Any = None) -> torch.Tensor:
        raise AttributeError("L1Regularizer is a regulariser of SpladeLoss; do not call it alone.")

    def get_config_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold}
