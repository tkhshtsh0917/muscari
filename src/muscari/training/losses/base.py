"""Shared checks of the losses that wrap the base loss of ``SpladeLoss``."""

from __future__ import annotations

from typing import Any

import torch


def require_base_loss(loss: torch.nn.Module) -> None:
    """Raise ``ValueError`` unless ``loss`` can be the base loss of ``SpladeLoss``."""
    if not hasattr(loss, "compute_loss_from_embeddings"):
        raise ValueError("The inner loss must have compute_loss_from_embeddings, as the base losses of SpladeLoss do.")


def as_loss_dict(value: Any) -> dict[str, torch.Tensor]:
    """The named parts of a base loss; a single tensor is the ``base_loss``."""
    return dict(value) if isinstance(value, dict) else {"base_loss": value}
