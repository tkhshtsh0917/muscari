"""Look at an SAE the way a retrieval index would: per text.

A sparse retriever does not store token activations. It pools them into one vector per query
or document, usually with a maximum over tokens, and an inverted index then pays for every
non-zero dimension. ``evaluate_texts`` measures the dictionary after that pooling.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..encoding import EncodedText
from ..sae import ExportedSAE
from ..sae.quality import DENSE_FREQUENCY
from .batching import firings, kinds_of, token_batches, token_layout


class _PooledCounts:
    """Per kind of text: texts, tokens, and in how many texts each latent is active."""

    def __init__(self, kind_index: dict[str, int], num_latents: int) -> None:
        self.kind_index = kind_index
        self.num_latents = num_latents

        self.text_counts = torch.zeros(len(kind_index), dtype=torch.long)
        self.token_counts = torch.zeros(len(kind_index), dtype=torch.long)
        self.document_counts = torch.zeros((len(kind_index), num_latents), dtype=torch.long)
        self.active_per_text: list[torch.Tensor] = []
        self.text_kinds: list[torch.Tensor] = []

    def add(self, sae: ExportedSAE, batch: Sequence[EncodedText]) -> None:
        lengths, text_index = token_layout(batch)
        batch_kind = torch.tensor([self.kind_index[text.kind] for text in batch])
        rows, latents, _ = firings(sae, batch)

        # One entry per (text, latent) pair, however many tokens of the text fire the latent.
        pairs = torch.unique(text_index[rows] * self.num_latents + latents)
        pair_text, pair_latent = pairs // self.num_latents, pairs % self.num_latents

        self.document_counts.view(-1).index_add_(
            0,
            batch_kind[pair_text] * self.num_latents + pair_latent,
            torch.ones_like(pairs),
        )
        self.active_per_text.append(torch.bincount(pair_text, minlength=len(batch)))
        self.text_kinds.append(batch_kind)
        self.text_counts += torch.bincount(batch_kind, minlength=len(self.kind_index))
        self.token_counts.index_add_(0, batch_kind, lengths)

    def probabilities(self) -> dict[str, torch.Tensor]:
        """Share of the texts of each kind in which each latent is active."""
        return {
            kind: self.document_counts[index].float() / self.text_counts[index]
            for kind, index in self.kind_index.items()
        }

    def summary(self, kind: str, probability: torch.Tensor) -> dict[str, Any]:
        index = self.kind_index[kind]
        l0 = torch.cat(self.active_per_text).float()[torch.cat(self.text_kinds) == index]

        return {
            "texts": int(self.text_counts[index]),
            "tokens_per_text": int(self.token_counts[index]) / int(self.text_counts[index]),
            "l0": l0.mean().item(),
            "l0_median": l0.median().item(),
            "l0_p95": l0.quantile(0.95).item(),
            "never_fired_frac": (probability == 0).float().mean().item(),
            "dense_frac": (probability > DENSE_FREQUENCY).float().mean().item(),
            "max_document_frequency": probability.max().item(),
        }


@torch.no_grad()
def evaluate_texts(
    sae: ExportedSAE,
    texts: Sequence[EncodedText],
    batch_tokens: int = 1024,
) -> dict[str, Any]:
    """Measure the pooled, per-text vectors that a sparse index would store.

    A latent is active in a text when it is active on at least one of its tokens, which is the
    sparsity pattern of max pooling. Saturating the values, for example with ``log1p``, does
    not change it.

    Returns:
        ``by_kind``: for each kind, the number of texts, the mean tokens per text, the mean,
        median and 95th percentile of active latents per text (``l0``), the share of latents
        never active (``never_fired_frac``), the share active in more than 10% of the texts
        (``dense_frac``) and the largest share of texts one latent is active in
        (``max_document_frequency``).

        ``flops``: for each pair of kinds, the sum over latents of the product of their
        activation probabilities. This estimates the number of multiplications when a text of
        one kind is scored against a text of the other through an inverted index. It is the
        FLOPS figure as naver/splade computes it from a query index and a document index.

    Raises:
        ValueError: if ``texts`` is empty.
    """
    if not texts:
        raise ValueError("texts is empty.")

    counts = _PooledCounts(kinds_of(texts), sae.num_latents)
    for batch in token_batches(texts, batch_tokens):
        counts.add(sae, batch)

    probabilities = counts.probabilities()
    kinds = list(probabilities)
    flops = [
        {"kinds": [first, second], "flops": (probabilities[first] * probabilities[second]).sum().item()}
        for position, first in enumerate(kinds)
        for second in kinds[position:]
    ]

    by_kind = {kind: counts.summary(kind, probability) for kind, probability in probabilities.items()}
    return {"by_kind": by_kind, "flops": flops}
