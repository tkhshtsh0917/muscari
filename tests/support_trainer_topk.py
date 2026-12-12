"""Shared pieces of the Top-K trainer tests: a small configuration and sparse synthetic data."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from muscari import TopKTrainerConfig


def small_config(**overrides: Any) -> TopKTrainerConfig:
    arguments: dict[str, Any] = {
        "num_latents": 64,
        "k": 2,
        "aux_k": 8,
        "dead_after_tokens": 2_000,
        "total_tokens": 256 * 40,
        "batch_tokens": 256,
        "log_every": 10,
        "device": "cpu",
    }
    arguments.update(overrides)
    return TopKTrainerConfig(**arguments)


def sparse_dictionary_batches(
    n_batches: int, *, batch: int = 256, d_in: int = 16, seed: int = 42
) -> list[torch.Tensor]:
    """Activations that are sums of two out of 32 fixed directions with positive weights."""
    dictionary = F.normalize(torch.randn(32, d_in, generator=torch.Generator().manual_seed(1234)), dim=-1)
    generator = torch.Generator().manual_seed(seed)

    batches = []
    for _ in range(n_batches):
        chosen = torch.randint(32, (batch, 2), generator=generator)
        weights = torch.rand(batch, 2, generator=generator) + 0.5
        batches.append((weights.unsqueeze(-1) * dictionary[chosen]).sum(dim=1) + 1.0)
    return batches
