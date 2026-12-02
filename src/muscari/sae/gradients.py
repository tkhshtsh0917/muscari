"""Gradients of the selected entries of the sparse encoding, accumulated into given buffers.

With ``g = d loss / d pre`` restricted to the selected entries, ``grad_bias[m] = sum_b g[b, m]``,
``grad_weight[m] = sum_b g[b, m] (x[b] - b_dec)`` and ``grad_x[b] = sum_m g[b, m] weight[m]``.
"""

from __future__ import annotations

from typing import Any

import torch

from . import kernels


def selected_grads(
    grads: torch.Tensor,
    indices: torch.Tensor,
    centered: torch.Tensor,
    weight: torch.Tensor,
    grad_bias: torch.Tensor,
    grad_weight: torch.Tensor | None,
    grad_x: torch.Tensor | None,
) -> None:
    """Accumulate the gradients of the main selection into the given buffers."""
    grad_bias.index_add_(0, indices.reshape(-1), grads.reshape(-1))

    if grad_weight is not None:
        kernels.add_outer_to_rows(grad_weight, indices, grads, centered)
    if grad_x is not None:
        grad_x += kernels.sum_selected_rows(grads, indices, weight)


def auxiliary_grads(
    ctx: Any,
    grads: torch.Tensor,
    aux_indices: torch.Tensor,
    dead_index: torch.Tensor,
    centered: torch.Tensor,
    weight: torch.Tensor,
    grad_bias: torch.Tensor,
    grad_weight: torch.Tensor | None,
    grad_x: torch.Tensor | None,
) -> None:
    """Accumulate the gradients of the auxiliary selection, densely or through gathers."""
    if kernels.use_dense_aux(dead_index.numel(), aux_indices.shape[1], weight.device):
        dense = grads.new_zeros((centered.shape[0], dead_index.numel())).scatter_(1, ctx.aux_local, grads)
        grad_bias.index_add_(0, dead_index, dense.sum(dim=0))

        if grad_weight is not None:
            grad_weight.index_add_(0, dead_index, dense.T @ centered)
    else:
        grad_bias.index_add_(0, aux_indices.reshape(-1), grads.reshape(-1))

        if grad_weight is not None:
            kernels.add_outer_to_rows(grad_weight, aux_indices, grads, centered)

    if grad_x is not None:
        grad_x += kernels.sum_selected_rows(grads, aux_indices, weight)
