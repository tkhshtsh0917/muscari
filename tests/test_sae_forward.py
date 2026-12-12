"""The Top-K SAE's forward pass and its loss against dense autograd."""

from __future__ import annotations

import pytest
import torch
from support_sae import dense_loss, gradients, make_sae
from tiny import grad_of

from muscari.sae import kernels as sae_module


def test_forward_matches_the_dense_formula() -> None:
    sae = make_sae()
    x = torch.randn(17, sae.d_in)

    assert torch.allclose(sae(x), dense_loss(sae, x, None, 0)["recon"], atol=1e-5)


def test_encode_returns_the_k_largest_preactivations_after_relu() -> None:
    sae = make_sae()
    x = torch.randn(9, sae.d_in)
    values, indices = sae.encode(x)

    pre = (x - sae.b_dec) @ sae.encoder.weight.T + sae.encoder.bias
    expected = pre.topk(sae.k, dim=-1).values.relu()

    assert values.shape == indices.shape == (9, sae.k)
    assert torch.allclose(values.sort(dim=-1, descending=True).values, expected, atol=1e-6)
    assert torch.allclose(pre.gather(-1, indices).relu(), values, atol=1e-6)


@pytest.mark.parametrize("dense_aux_ratio", [0, 10**6], ids=["gathered-aux", "dense-aux"])
@pytest.mark.parametrize("aux_k", [0, 8, 100])
def test_loss_and_gradients_match_dense_autograd(
    monkeypatch: pytest.MonkeyPatch, aux_k: int, dense_aux_ratio: int
) -> None:
    monkeypatch.setattr(sae_module, "_DENSE_AUX_RATIO", dense_aux_ratio)
    sae = make_sae()
    x = torch.randn(64, sae.d_in)
    dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    dead[20:] = True

    sparse = sae.loss(x, dead_mask=dead, aux_k=aux_k)
    dense = dense_loss(sae, x, dead, aux_k)

    assert sparse["fvu"].item() == pytest.approx(dense["fvu"].item(), rel=1e-5)
    assert sparse["aux"].item() == pytest.approx(dense["aux"].item(), rel=1e-5)
    for ours, reference in zip(
        gradients(sae, sparse["fvu"] + 0.5 * sparse["aux"]),
        gradients(sae, dense["fvu"] + 0.5 * dense["aux"]),
        strict=True,
    ):
        assert torch.allclose(ours, reference, atol=1e-6)


def test_loss_runs_under_bfloat16_autocast() -> None:
    sae = make_sae()
    x = torch.randn(64, sae.d_in)
    dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    dead[20:] = True

    exact = sae.loss(x, dead_mask=dead, aux_k=8)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mixed = sae.loss(x, dead_mask=dead, aux_k=8)
    (mixed["fvu"] + mixed["aux"]).backward()

    assert mixed["fvu"].item() == pytest.approx(exact["fvu"].item(), rel=0.05)
    assert all(grad_of(parameter).dtype == torch.float32 for parameter in sae.parameters())
    assert all(torch.isfinite(grad_of(parameter)).all() for parameter in sae.parameters())
