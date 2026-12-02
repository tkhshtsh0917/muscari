"""Encode collected texts with an SAE in batches and lay out where each firing falls."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch

from ..encoding import EncodedText
from ..sae import ExportedSAE


def token_batches(texts: Sequence[EncodedText], batch_tokens: int) -> Iterator[list[EncodedText]]:
    """Group whole texts into batches of roughly ``batch_tokens`` activations."""
    batch: list[EncodedText] = []
    size = 0

    for text in texts:
        batch.append(text)
        size += text.activations.shape[0]

        if size >= batch_tokens:
            yield batch
            batch, size = [], 0

    if batch:
        yield batch


def firings(sae: ExportedSAE, batch: Sequence[EncodedText]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the tokens of ``batch`` and return the row, latent and value of every firing, on the CPU.

    Only the encoding runs on the device of the SAE; the bookkeeping that follows is small.
    """
    features = sae.encode(torch.cat([text.activations for text in batch]).to(sae.encoder_weight.device))
    rows, latents = (features > 0).nonzero(as_tuple=True)

    return rows.cpu(), latents.cpu(), features[rows, latents].float().cpu()


def token_layout(batch: Sequence[EncodedText]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the number of tokens of each text in ``batch`` and, for every token, the row of its text."""
    lengths = torch.tensor([text.activations.shape[0] for text in batch])
    return lengths, torch.repeat_interleave(torch.arange(len(batch)), lengths)


def kinds_of(texts: Sequence[EncodedText]) -> dict[str, int]:
    """Index of every kind of text, in order of first appearance."""
    kinds = dict.fromkeys(text.kind for text in texts)
    return {kind: index for index, kind in enumerate(kinds)}
