"""Encode texts with a sparse encoder in chunks, reporting progress."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch


def encode(encode_fn: Callable[..., Any], texts: Sequence[str], batch_size: int) -> torch.Tensor:
    """Dense vectors of ``texts`` on the model's device, in float32."""
    vectors: torch.Tensor = encode_fn(
        list(texts),
        batch_size=batch_size,
        convert_to_tensor=True,
        convert_to_sparse_tensor=False,
    )
    return vectors.float()


def chunks(count: int, size: int, what: str = "") -> Iterable[tuple[int, int]]:
    """``(start, end)`` of consecutive chunks; with ``what`` set, progress goes to stderr."""
    started = time.perf_counter()

    for index, start in enumerate(range(0, count, size)):
        yield start, min(start + size, count)

        if what and (index % 10 == 9 or start + size >= count):
            done = min(start + size, count)
            seconds = time.perf_counter() - started
            print(f"encoded {done}/{count} {what} in {seconds:.0f} s", file=sys.stderr, flush=True)
