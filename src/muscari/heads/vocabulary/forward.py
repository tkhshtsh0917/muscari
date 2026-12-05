"""The forward pass of ``VocabularyPooling``: score, cap, fan out, max-pool per text and fold."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..capacity import TermCapacity
from ..pooled import pool_device
from ..scores import token_scores


class VocabularyForward:
    """Mixin with the forward pass of ``VocabularyPooling``; see that class for the attributes it reads."""

    embedding_dimension: int
    shift: float
    fan_out: int | None
    masked_tokens: list[int]
    probability_threshold: float | None
    temperature: float
    energy: float
    energy_center: float
    saturation: str
    term_capacity: TermCapacity | None
    fold_index: torch.Tensor | None
    training: bool

    def _content_tokens(self, features: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
        raise NotImplementedError

    def _activate(self, scores: torch.Tensor) -> torch.Tensor:
        """The positive part of ``scores``, through ``log(1 + x)`` when the head saturates."""
        positive = F.relu(scores)
        return torch.log1p(positive) if self.saturation == "log1p" else positive

    def _capped(self, scores: torch.Tensor) -> torch.Tensor:
        """``scores`` less the bias of every entry that is over its capacity."""
        if self.term_capacity is None:
            return scores

        bias = self.term_capacity.bias
        if self.fold_index is not None:
            bias = bias[self.fold_index]

        return scores - bias.to(scores.device)

    def forward(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Add ``sentence_embedding`` ``(batch, embedding_dimension)`` to ``features``."""
        logits, rows, batch_size = self._content_tokens(features)
        device = logits.device

        with torch.autocast(device_type=device.type, enabled=False):
            weights, keys = self._weights(logits)
            pooled = self._pool(weights, keys, rows, batch_size, pool_device(device))
            pooled = self._fold(pooled).to(device)

        # Only passes that build a graph count: GradCache first encodes every mini-batch without
        # gradients and then again with them, and each text must be seen once.
        if self.training and self.term_capacity is not None and torch.is_grad_enabled():
            self.term_capacity.observe(pooled)

        features["sentence_embedding"] = pooled
        return features

    def _weights(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Activated scores of every content token, and the entries they belong to after the fan-out.

        Without a fan-out the weights cover the whole vocabulary and the entries are ``None``.
        """
        scores = token_scores(
            logits.float(),
            shift=self.shift,
            probability_threshold=self.probability_threshold,
            temperature=self.temperature,
            energy=self.energy,
            energy_center=self.energy_center,
        )
        scores = self._capped(scores)

        if self.masked_tokens:
            masked = torch.tensor(self.masked_tokens, dtype=torch.long, device=logits.device)
            scores = scores.index_fill(1, masked, -1e4)

        if self.fan_out is None:
            return self._activate(scores), None

        kept, keys = scores.topk(self.fan_out, dim=1)
        return self._activate(kept), keys

    def _pool(
        self,
        weights: torch.Tensor,
        keys: torch.Tensor | None,
        rows: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """``(batch_size, embedding_dimension)`` maximum over each text's tokens, on ``device``."""
        pooled = torch.zeros(batch_size, self.embedding_dimension, device=device)
        weights, rows = weights.to(device), rows.to(device)
        outputs = []

        for row in range(batch_size):
            mine = rows == row
            if keys is None:
                outputs.append(weights[mine].amax(dim=0) if mine.any() else pooled[row])
                continue

            entries = keys[mine.to(keys.device)].reshape(-1).to(device)
            outputs.append(pooled[row].scatter_reduce(0, entries, weights[mine].reshape(-1), "amax"))

        return torch.stack(outputs) if outputs else pooled

    def _fold(self, pooled: torch.Tensor) -> torch.Tensor:
        """Give every group's largest weight to the entry that stands for it, and zero to the others."""
        if self.fold_index is None:
            return pooled

        groups = self.fold_index.to(pooled.device).expand(pooled.shape[0], -1)
        return torch.zeros_like(pooled).scatter_reduce(1, groups, pooled, "amax", include_self=True)
