"""Measure the content-token logits of a vocabulary head to set its shift."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from ..routes import head_of
from .pooling import VocabularyPooling


def _head(model: SparseEncoder) -> VocabularyPooling:
    """The head documents pass through, which must be a ``VocabularyPooling``."""
    head = head_of(model, "document")
    if not isinstance(head, VocabularyPooling):
        raise TypeError("The model's document head must be a VocabularyPooling.")

    return head


@torch.no_grad()
def sample_content_logits(
    model: SparseEncoder,
    texts: Sequence[str],
    *,
    samples_per_batch: int = 200_000,
    batch_size: int = 16,
    seed: int = 42,
) -> torch.Tensor:
    """A random sample of the content-token logits of ``texts`` encoded as documents, before the shift.

    Every batch contributes a uniform random sample of at most ``samples_per_batch`` of its
    ``(token, vocabulary)`` logits, drawn with ``seed``, so memory does not grow with the
    vocabulary. The model's document head must be a ``VocabularyPooling``.
    """
    head = _head(model)
    generator = torch.Generator().manual_seed(seed)
    captured: list[torch.Tensor] = []

    def capture(module: Any, args: Any, output: Any) -> None:
        logits, _, _ = head._content_tokens(args[0])
        flat = logits.float().reshape(-1)
        if flat.numel() > samples_per_batch:
            flat = flat[torch.randint(flat.numel(), (samples_per_batch,), generator=generator).to(flat.device)]
        captured.append(flat.cpu())

    handle = head.register_forward_hook(capture)
    try:
        model.encode_document(list(texts), batch_size=batch_size, convert_to_tensor=True)
    finally:
        handle.remove()

    values = torch.cat(captured)
    if values.numel() > 16_000_000:  # torch.quantile's limit
        values = values[torch.randperm(values.numel(), generator=generator)[:16_000_000]]

    return values


def estimate_shift(
    model: SparseEncoder,
    texts: Sequence[str],
    *,
    quantile: float = 0.999,
    samples_per_batch: int = 200_000,
    batch_size: int = 16,
    seed: int = 42,
) -> float:
    """The ``quantile`` of the content-token logits of ``texts`` encoded as documents.

    The logits are sampled as ``sample_content_logits`` describes.
    """
    values = sample_content_logits(model, texts, samples_per_batch=samples_per_batch, batch_size=batch_size, seed=seed)
    return float(torch.quantile(values, quantile))
