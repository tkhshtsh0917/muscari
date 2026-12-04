"""The forward pass of ``SAEPooling``: select latents per token, saturate, max-pool per text."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..pooled import max_by_key
from .selection import LoadBalance, select_above, select_topk


class SAEForward:
    """Mixin with the forward pass of ``SAEPooling``; see that class for the attributes it reads."""

    num_latents: int
    k: int | None
    activation: str
    saturation: str
    normalize_states: bool
    masked_latents: list[int]
    trainable: bool
    token_chunk: int
    training: bool
    balance_terms: list[torch.Tensor] | None
    encoder_weight: torch.nn.Parameter
    encoder_bias: torch.nn.Parameter
    threshold: torch.Tensor | None
    gate: torch.nn.Parameter | None

    def _content_tokens(self, features: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
        raise NotImplementedError

    def forward(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Add ``sentence_embedding`` ``(batch, num_latents)`` to ``features``."""
        states, rows, batch_size = self._content_tokens(features)

        # The product over all latents is the expensive part; keep it in float32 and in chunks.
        with torch.autocast(device_type=states.device.type, enabled=False):
            states = states.float()
            if self.normalize_states:
                states = F.normalize(states, dim=-1)

            keys, values = self._select(states, rows)
            activations = [self._saturate(F.relu(torch.cat(values)))] if keys else []

            pooled = max_by_key(keys, activations, batch_size, self.num_latents, states.device)
            pooled = self._mask_and_gate(pooled)

        features["sentence_embedding"] = pooled
        return features

    def _balancing(self, states: torch.Tensor) -> bool:
        """Whether this forward adds a load-balance term: training, with a graph, and a list to add to."""
        return (
            self.balance_terms is not None
            and self.training
            and torch.is_grad_enabled()
            and (states.requires_grad or self.trainable)
            and states.shape[0] > 0
        )

    def _select(self, states: torch.Tensor, rows: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Keys and values of the kept entries of every content token, ``token_chunk`` tokens at a time."""
        balance = LoadBalance(self.num_latents, states, self._latent_probability) if self._balancing(states) else None
        keys, values = [], []

        # A model cast to half precision casts these too; the states are float32 here, so they must match.
        weight, bias = self.encoder_weight.float(), self.encoder_bias.float()

        for start in range(0, states.shape[0], self.token_chunk):
            chunk = states[start : start + self.token_chunk]
            chunk_rows = rows[start : start + self.token_chunk]

            if self.activation == "topk":
                assert self.k is not None
                chunk_keys, chunk_values, latents = select_topk(chunk, chunk_rows, weight, bias, self.k)
            else:
                assert self.threshold is not None
                chunk_keys, chunk_values, latents = select_above(
                    chunk, chunk_rows, weight, bias, self.threshold.float()
                )

            keys.append(chunk_keys)
            values.append(chunk_values)
            if balance is not None:
                balance.add(chunk, latents)

        if balance is not None and self.balance_terms is not None:
            self.balance_terms.append(balance.term(states.shape[0]))

        return keys, values

    def _saturate(self, activations: torch.Tensor) -> torch.Tensor:
        return torch.log1p(activations) if self.saturation == "log1p" else activations

    def _mask_and_gate(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.masked_latents:
            mask = torch.ones(self.num_latents, dtype=pooled.dtype, device=pooled.device)
            mask[self.masked_latents] = 0
            pooled = pooled * mask

        if self.gate is not None:
            pooled = pooled * F.relu(self.gate)

        return pooled

    def _latent_probability(self, chunk: torch.Tensor) -> torch.Tensor:
        """Sum over the tokens of ``chunk`` of the softmax of their pre-activations."""
        return F.linear(chunk, self.encoder_weight.float(), self.encoder_bias.float()).softmax(dim=-1).sum(dim=0)
