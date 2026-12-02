"""Running counts behind ``latent_statistics``: where and on which tokens each latent fires."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch

from ..encoding import EncodedText
from ..sae import ExportedSAE
from .batching import firings, token_layout


class LatentCounts:
    """Counts per latent, per kind of text and per ``(latent, token)`` pair."""

    def __init__(self, kind_index: dict[str, int], num_latents: int, vocabulary: int) -> None:
        self.kind_index = kind_index
        self.num_latents = num_latents
        self.vocabulary = vocabulary

        self.fire_counts = torch.zeros((len(kind_index), num_latents), dtype=torch.long)
        self.kind_tokens = torch.zeros(len(kind_index), dtype=torch.long)
        self.text_counts = torch.zeros(num_latents, dtype=torch.long)
        self.activation_sums = torch.zeros(num_latents, dtype=torch.float64)
        self.position_sums = torch.zeros(num_latents, dtype=torch.float64)
        self.first_counts = torch.zeros(num_latents, dtype=torch.long)
        self.last_counts = torch.zeros(num_latents, dtype=torch.long)
        self.token_counts = torch.zeros(vocabulary, dtype=torch.long)
        self.pair_keys: list[torch.Tensor] = []

    def add(self, sae: ExportedSAE, batch: Sequence[EncodedText]) -> None:
        lengths, text_index = token_layout(batch)
        starts = lengths.cumsum(0) - lengths
        position = torch.arange(int(lengths.sum())) - starts[text_index]
        last = lengths[text_index] - 1
        relative = position.double() / last.clamp_min(1)

        token_kind = torch.tensor([self.kind_index[text.kind] for text in batch])[text_index]
        token_ids = torch.cat([text.token_ids for text in batch]).cpu()
        rows, latents, values = firings(sae, batch)
        n = self.num_latents

        self.fire_counts.view(-1).index_add_(0, token_kind[rows] * n + latents, torch.ones_like(latents))
        self.kind_tokens += torch.bincount(token_kind, minlength=len(self.kind_index))
        text_pairs = torch.unique(text_index[rows] * n + latents)
        self.text_counts += torch.bincount(text_pairs % n, minlength=n)

        self.activation_sums.index_add_(0, latents, values.double())
        self.position_sums.index_add_(0, latents, relative[rows])
        self.first_counts += torch.bincount(latents[position[rows] == 0], minlength=n)
        self.last_counts += torch.bincount(latents[position[rows] == last[rows]], minlength=n)

        self.token_counts += torch.bincount(token_ids, minlength=self.vocabulary)
        self.pair_keys.append(latents * self.vocabulary + token_ids[rows])

    def top_tokens(self, top_n: int) -> dict[int, list[dict[str, Any]]]:
        """Up to ``top_n`` tokens per latent, most frequent first, with their share and rate."""
        keys, pair_counts = torch.cat(self.pair_keys).unique(return_counts=True)
        pair_latents = keys // self.vocabulary
        pair_tokens = keys % self.vocabulary

        # Order the pairs by latent, and by count inside each latent, then keep the first top_n.
        by_count = pair_counts.argsort(descending=True, stable=True)
        order = by_count[pair_latents[by_count].argsort(stable=True)]
        sorted_latents = pair_latents[order]
        group_start = torch.searchsorted(sorted_latents, torch.arange(self.num_latents))
        rank = torch.arange(order.shape[0]) - group_start[sorted_latents]
        kept = order[rank < top_n]

        fired = self.fire_counts.sum(0)
        top: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for latent, token, count in zip(
            pair_latents[kept].tolist(),
            pair_tokens[kept].tolist(),
            pair_counts[kept].tolist(),
            strict=True,
        ):
            top[latent].append(
                {
                    "token_id": token,
                    "share": count / int(fired[latent]),
                    "token_rate": count / int(self.token_counts[token]),
                }
            )

        return top
