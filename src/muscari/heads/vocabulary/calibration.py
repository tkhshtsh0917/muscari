"""Measure the content-token logits of a vocabulary head to set its shift and energy center."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from ..routes import head_of
from ..scores import token_energy
from .pooling import VocabularyPooling


def _head(model: SparseEncoder) -> VocabularyPooling:
    """The head documents pass through, which must be a ``VocabularyPooling``."""
    head = head_of(model, "document")
    if not isinstance(head, VocabularyPooling):
        raise TypeError("The model's document head must be a VocabularyPooling.")

    return head


@torch.no_grad()
def _content_logits(
    model: SparseEncoder,
    texts: Sequence[str],
    batch_size: int,
    reduce: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``reduce`` of the float32 content-token logits of every batch of ``texts`` as documents, joined."""
    head = _head(model)
    captured: list[torch.Tensor] = []

    def capture(module: Any, args: Any, output: Any) -> None:
        logits, _, _ = head._content_tokens(args[0])
        captured.append(reduce(logits.float()).cpu())

    handle = head.register_forward_hook(capture)
    try:
        model.encode_document(list(texts), batch_size=batch_size, convert_to_tensor=True)
    finally:
        handle.remove()

    return torch.cat(captured)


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
    generator = torch.Generator().manual_seed(seed)

    def sample(logits: torch.Tensor) -> torch.Tensor:
        flat = logits.reshape(-1)
        if flat.numel() <= samples_per_batch:
            return flat

        return flat[torch.randint(flat.numel(), (samples_per_batch,), generator=generator).to(flat.device)]

    values = _content_logits(model, texts, batch_size, sample)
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


def estimate_energy_center(
    model: SparseEncoder,
    texts: Sequence[str],
    *,
    quantile: float = 0.5,
    batch_size: int = 16,
) -> float:
    """The ``quantile`` of the log-sum-exp of the content-token logits of ``texts`` as documents.

    The logits are divided by the head's temperature first, as its forward pass does.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.
    """
    temperature = _head(model).temperature
    energies = _content_logits(model, texts, batch_size, lambda logits: token_energy(logits, temperature))

    return float(torch.quantile(energies, quantile))
