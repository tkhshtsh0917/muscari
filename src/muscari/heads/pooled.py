"""Max pooling of scattered ``(text, dimension)`` activations into one vector per text."""

from __future__ import annotations

import torch


def pool_device(device: torch.device) -> torch.device:
    """Where to take the maximum: the CPU for Apple MPS, whose scatter does not cover this
    reduction in every supported PyTorch release, and ``device`` otherwise."""
    return torch.device("cpu") if device.type == "mps" else device


def max_by_key(
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    batch_size: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """``(batch_size, width)`` maxima of ``values`` per key ``row * width + dimension``, at least 0.

    The result is on ``device``; the reduction runs where ``pool_device`` says.
    """
    target = pool_device(device)
    pooled = torch.zeros(batch_size * width, device=target)

    if keys:
        pooled = pooled.scatter_reduce(
            0,
            torch.cat(keys).to(target),
            torch.cat(values).to(target),
            reduce="amax",
            include_self=True,
        )

    return pooled.view(batch_size, width).to(device)
