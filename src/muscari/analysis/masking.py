"""Masked inputs and the masked-language-model loss with the content states replaced."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from ..encoding import EncoderActivationSource

Replacement = Callable[[torch.Tensor], torch.Tensor]
Observer = Callable[[torch.Tensor], None]


class MaskedBatch(NamedTuple):
    """One batch with some content tokens replaced by the mask token; all tensors on the CPU."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    content: torch.Tensor
    masked: torch.Tensor
    labels: torch.Tensor


def masked_batches(
    source: EncoderActivationSource,
    texts: Sequence[tuple[str, str]],
    *,
    mask_probability: float,
    batch_size: int,
    seed: int,
) -> list[MaskedBatch]:
    """Tokenize ``(kind, text)`` pairs as ``source`` does and mask content tokens at random.

    Batches in which nothing was masked are left out.
    """
    generator = torch.Generator().manual_seed(seed)
    ordered = sorted(texts, key=lambda item: len(item[1]))
    batches = []

    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        encoding, content = source.tokenize([kind for kind, _ in chunk], [text for _, text in chunk])
        masked = content & (torch.rand(content.shape, generator=generator) < mask_probability)
        if not masked.any():
            continue

        input_ids = encoding["input_ids"].clone()
        labels = input_ids[masked]
        input_ids[masked] = source.tokenizer.mask_token_id
        batches.append(MaskedBatch(input_ids, encoding["attention_mask"], content, masked, labels))

    return batches


def _content_hook(where: torch.Tensor, replace: Replacement | None, observe: Observer | None) -> Callable[..., Any]:
    """A forward hook on the encoder that shows and optionally replaces the states at ``where``."""

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        hidden = output.last_hidden_state
        if observe is not None:
            observe(hidden[where].float())

        if replace is not None:
            hidden = hidden.clone()
            hidden[where] = replace(hidden[where].float()).to(hidden.dtype)
            output.last_hidden_state = hidden

        return output

    return hook


def masked_loss(
    model: Any,
    batches: Sequence[MaskedBatch],
    device: torch.device,
    replace: Replacement | None = None,
    observe: Observer | None = None,
) -> float:
    """Sum of the cross-entropy over all masked positions, with the content states replaced."""
    total = 0.0

    for batch in batches:
        hook = _content_hook(batch.content.to(device), replace, observe)
        handle = model.base_model.register_forward_hook(hook)
        try:
            logits = model(
                input_ids=batch.input_ids.to(device),
                attention_mask=batch.attention_mask.to(device),
            ).logits
        finally:
            handle.remove()

        masked_logits = logits[batch.masked.to(device)].float()
        total += F.cross_entropy(masked_logits, batch.labels.to(device), reduction="sum").item()

    return total
