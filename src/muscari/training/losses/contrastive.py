"""A contrastive loss with distillation from a teacher, as the base loss of ``SpladeLoss``.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.losses import (
    SparseDistillKLDivLoss,
    SparseMarginMSELoss,
    SparseMultipleNegativesRankingLoss,
)


class ContrastiveWithDistillation(torch.nn.Module):
    """In-batch contrastive loss plus distillation from a teacher over each query's own candidates.

    The contrastive part ranks a query's positive above every document of the batch, with the
    scores multiplied by ``scale``. The KL part matches the softmax of the model's scores of the
    query's positive and hard negatives to the softmax of the teacher's scores ``labels``
    ``(batch, 1 + negatives)``. The MarginMSE part matches the differences between the score of
    the positive and of each negative to the teacher's differences. The soft-label part is the
    cross-entropy of the softmax of the model's scores against the teacher's probabilities
    ``sigmoid(labels)``, used as they are, without making them sum to one. It is the base loss
    of ``SpladeLoss`` or ``CachedSpladeLoss``, which add the regularisers.

    Two choices keep the contrastive and the KL part on one footing:

    - ``student_temperature`` defaults to ``1 / scale``, so the model's scores enter both
      softmaxes with the same factor. Setting the ``scale`` attribute of this loss, as
      ``LossScaleSchedule`` does, then moves both; a student temperature given explicitly stays.
    - ``distill_weight`` multiplies the plain KL divergence. ``SparseDistillKLDivLoss`` multiplies its
      value by the squared student temperature, after Hinton et al.; that factor is divided out
      here unless ``squared_temperature_factor`` is set. With it, a student temperature of 5
      makes the distillation 25 times larger than the same weight suggests, and a temperature
      below 1 makes it vanish.

    Published combinations:

    - contrastive and KL with weights 1 and 1: SlideOn; also the Shizuku models and SPARSEUP v2,
      with their own weights. How much the distillation adds differs between those sources.
    - KL and MarginMSE without the contrastive part (``contrastive_weight=0``): SPLADE-v3 and
      SAE-SPLADE, with weights 1 and 0.05 and no temperature.
    - KL alone (``contrastive_weight=0``) with a temperature on the model's scores only: SPLARE,
      ``student_temperature`` 80, 50 or 10 depending on the head, ``teacher_temperature`` 1.
    - the soft-label cross-entropy alone (``soft_label_weight=1``, the other weights 0): the
      first Japanese SPLADE models trained with YAST, whose labels are the scores between 0 and
      1 of two rerankers, averaged; its second version adds a KL term.

    The teacher's scores must be on a scale whose differences mean something after
    ``teacher_temperature``: logits, not probabilities. MarginMSE compares raw score
    differences, so it also ties the scale of the model's scores to the teacher's.
    """

    def __init__(
        self,
        model: SparseEncoder,
        *,
        scale: float = 1.0,
        distill_weight: float = 1.0,
        student_temperature: float | None = None,
        teacher_temperature: float = 1.0,
        squared_temperature_factor: bool = False,
        contrastive_weight: float = 1.0,
        margin_mse_weight: float = 0.0,
        soft_label_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if scale <= 0 or teacher_temperature <= 0 or (student_temperature is not None and student_temperature <= 0):
            raise ValueError("The scale and the temperatures must be positive.")
        weights = (distill_weight, contrastive_weight, margin_mse_weight, soft_label_weight)
        if min(weights) < 0 or sum(weights) == 0:
            raise ValueError("The weights must not be negative, and one of them must be positive.")

        self.model = model
        self.distill_weight = distill_weight
        self.contrastive_weight = contrastive_weight
        self.margin_mse_weight = margin_mse_weight
        self.soft_label_weight = soft_label_weight
        self.student_temperature = 1.0 / scale if student_temperature is None else student_temperature
        self.follows_scale = student_temperature is None
        self.squared_temperature_factor = squared_temperature_factor

        self.contrastive = SparseMultipleNegativesRankingLoss(model, scale=scale)
        self.distillation = SparseDistillKLDivLoss(
            model,
            student_temperature=self.student_temperature,
            teacher_temperature=teacher_temperature,
        )
        self.margin_mse = SparseMarginMSELoss(model)

    @property
    def scale(self) -> float:
        """The factor on the scores inside the contrastive part."""
        return float(self.contrastive.scale)

    @scale.setter
    def scale(self, value: float) -> None:
        self.contrastive.scale = value
        if self.follows_scale:
            self.student_temperature = 1.0 / value
            self.distillation.student_temperature = self.student_temperature

    def compute_loss_from_embeddings(
        self, embeddings: list[torch.Tensor], labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if labels is None:
            raise ValueError("The distillation needs the teacher's scores as labels.")

        losses: dict[str, torch.Tensor] = {}
        if self.contrastive_weight:
            contrastive = self.contrastive.compute_loss_from_embeddings(embeddings, labels)
            losses["base_loss"] = self.contrastive_weight * contrastive

        if self.distill_weight:
            distillation = self.distillation.compute_loss_from_embeddings(embeddings, labels.float())
            if not self.squared_temperature_factor:
                distillation = distillation / self.student_temperature**2
            losses["distillation_loss"] = self.distill_weight * distillation

        if self.margin_mse_weight:
            margin_mse = self.margin_mse.compute_loss_from_embeddings(embeddings, labels.float())
            losses["margin_mse_loss"] = self.margin_mse_weight * margin_mse

        if self.soft_label_weight:
            scores = torch.stack([(embeddings[0] * column).sum(dim=1) for column in embeddings[1:]], dim=1)
            soft_label = F.cross_entropy(scores, torch.sigmoid(labels.float()))
            losses["soft_label_loss"] = self.soft_label_weight * soft_label

        return losses

    def forward(self, sentence_features: Any, labels: Any = None) -> torch.Tensor:
        raise AttributeError("ContrastiveWithDistillation is the base loss of SpladeLoss; do not call it alone.")

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "distill_weight": self.distill_weight,
            "contrastive_weight": self.contrastive_weight,
            "margin_mse_weight": self.margin_mse_weight,
            "soft_label_weight": self.soft_label_weight,
            "squared_temperature_factor": self.squared_temperature_factor,
            "contrastive": self.contrastive.get_config_dict(),
            "distillation": self.distillation.get_config_dict(),
        }
