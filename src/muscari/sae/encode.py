"""Top-k encoding with a backward pass over the selected entries only.

Only ``k`` of the ``num_latents`` latents are active per token, and the gradient of the loss is
zero for every other latent. Plain autograd does not use this: it materialises a dense
``(batch, num_latents)`` gradient and multiplies it with the weights twice, which costs twice
the forward pass and gigabytes of memory. ``_SparseEncode`` propagates through the selected
entries only, so a training step is dominated by the single dense product
``W_enc (x - b_dec)`` of the forward pass.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .gradients import auxiliary_grads, selected_grads


class _SparseEncode(torch.autograd.Function):
    """Top-k pre-activations of ``W (x - b_dec) + b`` with a backward pass over selected entries.

    Returns ``(values, indices, aux_values, aux_indices)``. ``values`` holds the ``k`` largest
    pre-activations per token *before* ReLU. The auxiliary pair holds the ``aux_k`` largest
    pre-activations among the latents listed in ``dead_index`` and has zero columns when
    ``aux_k`` is 0. All indices are latent ids. The dense ``(batch, num_latents)``
    pre-activations exist only inside ``forward``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        b_dec: torch.Tensor,
        dead_index: torch.Tensor,
        k: int,
        aux_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = F.linear(x - b_dec, weight, bias)
        values, indices = pre.topk(k, dim=-1, sorted=False)

        if aux_k > 0:
            aux_values, aux_local = pre.index_select(1, dead_index).topk(aux_k, dim=-1, sorted=False)
            aux_indices = dead_index[aux_local]
        else:
            aux_values = pre.new_empty((x.shape[0], 0))
            aux_local = indices.new_empty((x.shape[0], 0))
            aux_indices = aux_local

        ctx.save_for_backward(x, weight, b_dec, dead_index, indices, aux_indices)
        ctx.aux_local = aux_local
        ctx.mark_non_differentiable(indices, aux_indices)
        return values, indices, aux_values, aux_indices

    @staticmethod
    def backward(
        ctx: Any,
        grad_values: torch.Tensor | None,
        _grad_indices: None,
        grad_aux_values: torch.Tensor | None,
        _grad_aux_indices: None,
    ) -> tuple[torch.Tensor | None, ...]:
        x, weight, b_dec, dead_index, indices, aux_indices = ctx.saved_tensors
        need_x, need_weight, need_bias, need_b_dec = ctx.needs_input_grad[:4]
        centered = x - b_dec

        # With g = d loss / d pre restricted to the selected entries:
        #   d pre[b, m] / d bias[m]   = 1            ->  grad_bias[m]   = sum_b g[b, m]
        #   d pre[b, m] / d weight[m] = x[b] - b_dec ->  grad_weight[m] = sum_b g[b, m] (x[b] - b_dec)
        #   d pre[b, m] / d x[b]      = weight[m]    ->  grad_x[b]      = sum_m g[b, m] weight[m]
        grad_bias = torch.zeros_like(weight[:, 0])
        grad_weight = torch.zeros_like(weight) if need_weight else None
        grad_x = torch.zeros_like(x) if need_x else None
        buffers = (grad_bias, grad_weight, grad_x)

        if grad_values is not None:
            selected_grads(grad_values.to(weight.dtype), indices, centered, weight, *buffers)
        if grad_aux_values is not None and aux_indices.shape[1] > 0:
            grads = grad_aux_values.to(weight.dtype)
            auxiliary_grads(ctx, grads, aux_indices, dead_index, centered, weight, *buffers)

        # b_dec enters every token's pre-activation with the opposite sign of x.
        grad_b_dec = -(grad_bias @ weight) if need_b_dec else None
        return grad_x, grad_weight, grad_bias if need_bias else None, grad_b_dec, None, None, None


def sparse_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest entries of ``x @ weight.T + bias`` per row and the columns they sit in.

    ``x`` is ``(batch, d_in)`` and ``weight`` is ``(num_latents, d_in)``. The values are returned
    before any ReLU. Gradients reach ``x``, ``weight`` and ``bias`` through the selected entries
    only, so the dense ``(batch, num_latents)`` product is never kept for the backward pass.
    """
    values, indices, _, _ = _SparseEncode.apply(
        x,
        weight,
        bias,
        x.new_zeros(x.shape[1]),
        torch.empty(0, dtype=torch.long, device=x.device),
        k,
        0,
    )
    return values, indices
