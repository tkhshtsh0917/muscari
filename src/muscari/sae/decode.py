"""Decode a sparse code without keeping the gathered decoder rows for the backward pass."""

from __future__ import annotations

from typing import Any

import torch

from . import kernels


class _SparseDecode(torch.autograd.Function):
    """``out[b] = sum_j values[b, j] * decoder[indices[b, j]]`` without a saved ``(batch, n, d)`` block.

    Advanced indexing would keep the gathered block alive for the backward pass: 6 GB for 8192
    tokens, 256 auxiliary latents and 768 dimensions. Here only ``values``, ``indices`` and
    ``decoder`` are saved and both passes walk over row chunks.
    """

    @staticmethod
    def forward(
        ctx: Any,
        values: torch.Tensor,
        indices: torch.Tensor,
        decoder: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(values, indices, decoder)
        return kernels.sum_selected_rows(values, indices, decoder)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, torch.Tensor | None]:
        values, indices, decoder = ctx.saved_tensors
        need_values, _, need_decoder = ctx.needs_input_grad

        grad_values = None
        if need_values:
            grad_values = torch.empty_like(values)
            step = kernels.rows_per_chunk(indices, decoder.shape[1])

            for start in range(0, values.shape[0], step):
                rows = slice(start, start + step)
                grad_values[rows] = torch.einsum("bd,bnd->bn", grad_out[rows], decoder[indices[rows]])

        grad_decoder = None
        if need_decoder:
            grad_decoder = torch.zeros_like(decoder)
            kernels.add_outer_to_rows(grad_decoder, indices, values, grad_out)

        return grad_values, None, grad_decoder


def sparse_decode(values: torch.Tensor, indices: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """Sum ``values[b, j] * decoder[indices[b, j]]`` over ``j``; ``values`` and ``indices`` are ``(batch, n)``."""
    result: torch.Tensor = _SparseDecode.apply(values, indices, decoder)
    return result
