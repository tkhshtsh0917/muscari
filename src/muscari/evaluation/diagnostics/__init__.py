"""Measurements for choosing the settings of a sparse retriever before training it.

Published values of the logit shift, the scale of the contrastive loss, the regulariser weight
and the distillation temperature differ by orders of magnitude between sources, because they
depend on the encoder, the head, the main loss and the teacher. The functions here measure the
quantities those settings act on, for the model and data at hand:

- ``head_report``: how dense the vectors are and how many dimensions fire for most texts.
- ``logit_report``: where the logits of a vocabulary head lie, and which share of them a given
  shift lets through.
- ``contrastive_report``: the contrastive loss at several scales of the scores.
- ``teacher_report``: how spread the teacher's scores are, and how peaked their softmax is at
  several temperatures.

Every function returns plain numbers. None of them recommends a value: what range is good is
reported by the sources for their own setups and is not known in general.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from .losses import QUANTILES, contrastive_report, teacher_report
from .vectors import encode_side, head_report, logit_report

__all__ = ["QUANTILES", "contrastive_report", "encode_side", "head_report", "logit_report", "teacher_report"]
