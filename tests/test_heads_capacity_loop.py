"""The capacity loop: when an entry gets a bias and how the bias moves."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("sentence_transformers")
from muscari.heads import TermCapacity  # noqa: E402


def _pooled(texts: int = 20, size: int = 6) -> torch.Tensor:
    """Entry 0 in every text, entry 1 in a tenth of them, the rest in none."""
    pooled = torch.zeros(texts, size)
    pooled[:, 0] = 1.0
    pooled[: texts // 10, 1] = 1.0
    return pooled


def test_only_an_entry_over_its_capacity_gets_a_bias() -> None:
    capacity = TermCapacity(6, capacity=0.2, window=100)

    for _ in range(20):
        capacity.observe(_pooled())

    assert capacity.share[0] > 0.9 and capacity.share[1] < 0.2
    assert capacity.bias[0] > 0
    assert torch.equal(capacity.bias[1:], torch.zeros(5))


def test_a_bias_returns_to_zero_when_the_entry_is_gone() -> None:
    capacity = TermCapacity(6, capacity=0.2, window=100)
    for _ in range(20):
        capacity.observe(_pooled())
    grown = capacity.bias[0].item()

    for _ in range(200):
        capacity.observe(torch.zeros(20, 6))

    assert grown > 0 and capacity.bias[0] == 0


def test_the_loop_holds_an_entry_near_its_capacity() -> None:
    # Entry 0 is carried by a text whenever its score, 3 minus the bias, beats that text's noise.
    generator = torch.Generator().manual_seed(0)
    capacity = TermCapacity(4, capacity=0.1, rate=0.25, window=500)
    shares = []

    for _ in range(600):
        noise = torch.randn(50, generator=generator)
        pooled = torch.zeros(50, 4)
        pooled[:, 0] = torch.relu(3.0 - capacity.bias[0] + noise)
        capacity.observe(pooled)
        shares.append((pooled[:, 0] > 0).float().mean().item())

    assert sum(shares[:20]) / 20 > 0.9
    assert sum(shares[-200:]) / 200 == pytest.approx(0.1, abs=0.05)


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="capacity"):
        TermCapacity(4, capacity=1.0)
    with pytest.raises(ValueError, match="positive"):
        TermCapacity(4, capacity=0.1, rate=0.0)
