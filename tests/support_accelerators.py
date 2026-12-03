"""Shared pieces of the hardware checks: the devices PyTorch can use here."""

from __future__ import annotations

import pytest
import torch

ACCELERATORS = [
    name
    for name, available in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available()))
    if available
]


@pytest.fixture(params=ACCELERATORS or ["unavailable"])
def device(request: pytest.FixtureRequest) -> str:
    return str(request.param)
