"""One loss under several caps on the number of non-zero weights.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import torch

from ..caps import Cap, cap_label, keep_largest
from .base import as_loss_dict, require_base_loss


class MatryoshkaCaps(torch.nn.Module):
    """A weighted sum of one loss computed under several caps on the number of non-zero weights.

    At every level ``(query, document)`` the query vectors keep their ``query`` largest weights
    and the document vectors their ``document`` largest, and ``loss`` is computed on the result;
    ``None`` on a side keeps everything. The gradient reaches only the weights a level keeps, so
    the largest weights of a vector learn to carry the ranking on their own. It is the base loss
    of ``SpladeLoss`` or ``CachedSpladeLoss``, whose regularisers see the vectors once, uncapped.

    Two published forms:

    - SPARSEUP v2 (arXiv 2611.09680v2) pairs the caps and weights the levels:
      ``caps=[(16, 64), (32, 128), (64, 256), (None, None)]`` with
      ``cap_weights=[0.05, 0.08, 0.1, 0.8]``. The paper lists levels and weights in this order; which
      weight belongs to which capped level is read from that order.
    - SlideOn (LightOn) takes every combination of query caps ``(128, 64, 32)`` and document caps
      ``(1024, 512)`` with equal weights and no uncapped level: ``MatryoshkaCaps.grid`` builds it.

    ``cap_weights`` default to ``1 / len(caps)`` each, the mean; given weights are used as they
    are, without normalising. A cap of a level should not exceed what the head can emit, or the
    level equals the uncapped one.

    Sentence Transformers has ``SparseMatryoshkaLoss`` on its main branch, after release 6.3. It
    wraps the whole loss instead of the base loss and takes the two sides as parallel lists
    (``max_active_dims``, ``query_max_active_dims``), which is the paired form here.
    """

    def __init__(
        self,
        loss: torch.nn.Module,
        caps: Sequence[Cap],
        cap_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        require_base_loss(loss)
        if not caps:
            raise ValueError("At least one level is needed.")
        for level in caps:
            if len(level) != 2 or any(side is not None and side <= 0 for side in level):
                raise ValueError(f"A level is (query, document) with positive integers or None, not {level!r}.")
        if cap_weights is not None and (len(cap_weights) != len(caps) or any(weight < 0 for weight in cap_weights)):
            raise ValueError("There must be one non-negative weight per level.")

        self.loss = loss
        self.caps = [(level[0], level[1]) for level in caps]
        self.cap_weights = [1.0 / len(caps)] * len(caps) if cap_weights is None else [float(w) for w in cap_weights]

    @classmethod
    def grid(
        cls,
        loss: torch.nn.Module,
        query_caps: Sequence[int | None],
        document_caps: Sequence[int | None],
    ) -> MatryoshkaCaps:
        """Every combination of a query cap and a document cap, equally weighted."""
        return cls(loss, list(itertools.product(query_caps, document_caps)))

    def compute_loss_from_embeddings(
        self, embeddings: list[torch.Tensor], labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        inner: Any = self.loss
        queries: dict[int | None, torch.Tensor] = {}
        documents: dict[int | None, list[torch.Tensor]] = {}
        total: dict[str, torch.Tensor] = {}

        for (query_cap, document_cap), weight in zip(self.caps, self.cap_weights, strict=True):
            if query_cap not in queries:
                queries[query_cap] = keep_largest(embeddings[0], query_cap)
            if document_cap not in documents:
                documents[document_cap] = [keep_largest(column, document_cap) for column in embeddings[1:]]
            value = inner.compute_loss_from_embeddings([queries[query_cap], *documents[document_cap]], labels)

            for name, part in as_loss_dict(value).items():
                total[name] = total[name] + weight * part if name in total else weight * part

        return total

    def forward(self, sentence_features: Any, labels: Any = None) -> torch.Tensor:
        raise AttributeError("MatryoshkaCaps is the base loss of SpladeLoss; do not call it alone.")

    def get_config_dict(self) -> dict[str, Any]:
        loss: Any = self.loss
        inner = loss.get_config_dict() if hasattr(loss, "get_config_dict") else {}
        return {
            "caps": [cap_label(level) for level in self.caps],
            "cap_weights": self.cap_weights,
            "loss": type(self.loss).__name__,
            **{f"loss_{name}": value for name, value in inner.items()},
        }
