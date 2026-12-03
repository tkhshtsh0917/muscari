"""Shared pieces of the Top-K SAE tests: a small SAE and a dense reference of its loss."""

from __future__ import annotations

import torch

from muscari import TopKSAE, normalized_mse


def make_sae(*, d_in: int = 12, num_latents: int = 40, k: int = 5) -> TopKSAE:
    torch.manual_seed(42)
    sae = TopKSAE(d_in, num_latents, k)
    with torch.no_grad():
        sae.b_dec.normal_()
        sae.encoder.bias.normal_(std=0.1)
    return sae


def dense_loss(sae: TopKSAE, x: torch.Tensor, dead: torch.Tensor | None, aux_k: int) -> dict[str, torch.Tensor]:
    """The textbook computation with dense codes and plain autograd, as an independent oracle."""
    pre = (x - sae.b_dec) @ sae.encoder.weight.T + sae.encoder.bias
    values, indices = pre.topk(sae.k, dim=-1)
    code = torch.zeros_like(pre).scatter(-1, indices, values.relu())
    recon = code @ sae.decoder + sae.b_dec
    fvu = normalized_mse(recon, x)

    aux = recon.new_zeros(())
    if dead is not None and aux_k > 0 and dead.any():
        aux_values, aux_indices = pre.masked_fill(~dead, float("-inf")).topk(min(aux_k, int(dead.sum())), dim=-1)
        aux_code = torch.zeros_like(pre).scatter(-1, aux_indices, aux_values.relu())
        aux = normalized_mse(aux_code @ sae.decoder, (x - recon).detach())
    return {"fvu": fvu, "aux": aux, "recon": recon}


def gradients(sae: TopKSAE, loss: torch.Tensor) -> list[torch.Tensor]:
    return list(torch.autograd.grad(loss, list(sae.parameters())))
