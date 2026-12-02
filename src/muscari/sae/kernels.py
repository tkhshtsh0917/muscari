"""Chunked gathers and scatters over selected rows, shared by the sparse encode and decode passes.

They use only gather, einsum and ``index_add_`` and therefore run on CPU, CUDA and MPS alike.
"""

from __future__ import annotations

import torch

# Upper bound on the elements of one gathered ``(rows, n, d_in)`` block.
_CHUNK_ELEMENTS = 1 << 25

# The auxiliary reconstruction touches ``aux_k`` latents per token, far more than ``k``. A
# gather moves data much more slowly than a matrix product multiplies it, so the auxiliary
# path prefers dense products restricted to the dead columns. On CUDA it always does: measured
# on an L4, the dense form was faster up to 90% dead latents at the same peak memory. Elsewhere
# it does so while the dead latents number at most this multiple of ``aux_k``; beyond that it
# falls back to gathers, whose time and memory do not grow with the number of dead latents (on
# a 7 GB CPU machine the dense form ran out of memory at 90% dead). Both give the same result.
_DENSE_AUX_RATIO = 64


def use_dense_aux(n_dead: int, aux_k: int, device: torch.device) -> bool:
    """Whether the auxiliary path uses dense products over the dead columns instead of gathers."""
    return device.type == "cuda" or n_dead <= _DENSE_AUX_RATIO * aux_k


def rows_per_chunk(indices: torch.Tensor, width: int) -> int:
    """Rows of a ``(batch, n)`` selection that fit in one gathered block of ``width`` columns."""
    return max(1, _CHUNK_ELEMENTS // max(1, indices.shape[1] * width))


def sum_selected_rows(weights: torch.Tensor, indices: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """``out[b] = sum_j weights[b, j] * matrix[indices[b, j]]``, computed in row chunks.

    ``weights`` and ``indices`` are ``(batch, n)``, ``matrix`` is ``(rows, width)`` and the
    result is ``(batch, width)``.
    """
    out = matrix.new_empty((weights.shape[0], matrix.shape[1]))
    step = rows_per_chunk(indices, matrix.shape[1])

    for start in range(0, weights.shape[0], step):
        rows = slice(start, start + step)
        out[rows] = torch.einsum("bn,bnd->bd", weights[rows], matrix[indices[rows]])

    return out


def add_outer_to_rows(
    target: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    vectors: torch.Tensor,
) -> None:
    """``target[indices[b, j]] += weights[b, j] * vectors[b]`` for all ``b, j``, in row chunks.

    ``target`` is ``(rows, width)``, ``indices`` and ``weights`` are ``(batch, n)`` and
    ``vectors`` is ``(batch, width)``. Repeated indices accumulate.
    """
    step = rows_per_chunk(indices, target.shape[1])

    for start in range(0, weights.shape[0], step):
        rows = slice(start, start + step)
        contributions = weights[rows].unsqueeze(-1) * vectors[rows].unsqueeze(1)
        target.index_add_(0, indices[rows].reshape(-1), contributions.reshape(-1, target.shape[1]))
