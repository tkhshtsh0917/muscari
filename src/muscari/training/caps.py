"""Caps on the number of non-zero weights of a sparse vector, for evaluation and for training.

A cap is a pair ``(query, document)``; ``None`` on a side keeps every weight of that side.
"""

from __future__ import annotations

import argparse

import torch

Cap = tuple[int | None, int | None]
FULL: Cap = (None, None)


def parse_cap(value: str) -> Cap:
    """``full`` or ``QUERY/DOCUMENT``, where either side may be ``full``: ``64/400``, ``full/256``."""
    if value == "full":
        return FULL
    parts = value.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"A cap is 'full' or 'QUERY/DOCUMENT', not {value!r}.")
    sides: list[int | None] = []
    for part in parts:
        if part == "full":
            sides.append(None)
        elif part.isdigit() and int(part) > 0:
            sides.append(int(part))
        else:
            raise argparse.ArgumentTypeError(f"A cap side is a positive integer or 'full', not {part!r}.")
    return sides[0], sides[1]


def cap_label(cap: Cap) -> str:
    if cap == FULL:
        return "full"
    return "/".join("full" if side is None else str(side) for side in cap)


def keep_largest(vectors: torch.Tensor, count: int | None) -> torch.Tensor:
    """Each row with all but its ``count`` largest weights set to zero; ``None`` keeps everything."""
    if count is None or count >= vectors.shape[1]:
        return vectors
    values, indices = vectors.topk(count, dim=1)
    return torch.zeros_like(vectors).scatter_(1, indices, values)
