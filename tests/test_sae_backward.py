"""The Top-K SAE's sparse backward pass: chunking, numerical checks and shared latents."""

from __future__ import annotations

import pytest
import torch
from support_sae import dense_loss, gradients, make_sae

from muscari.sae import kernels as sae_module
from muscari.sae.decode import _SparseDecode
from muscari.sae.encode import _SparseEncode


def test_gradients_are_independent_of_the_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sae_module, "_DENSE_AUX_RATIO", 0)  # route the auxiliary path through gathers
    sae = make_sae()
    x = torch.randn(64, sae.d_in)
    dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    dead[20:] = True

    def run() -> list[torch.Tensor]:
        out = sae.loss(x, dead_mask=dead, aux_k=8)
        return gradients(sae, out["fvu"] + out["aux"])

    whole = run()
    monkeypatch.setattr(sae_module, "_CHUNK_ELEMENTS", 1)  # one row per chunk
    row_by_row = run()

    for chunked, reference in zip(row_by_row, whole, strict=True):
        assert torch.allclose(chunked, reference, atol=1e-6)


def test_sparse_encode_passes_a_numerical_gradient_check(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(42)
    x = torch.randn(6, 5, dtype=torch.double, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.double, requires_grad=True)
    bias = torch.randn(11, dtype=torch.double, requires_grad=True)
    b_dec = torch.randn(5, dtype=torch.double, requires_grad=True)
    dead = torch.zeros(11, dtype=torch.bool)
    dead[6:] = True

    def encode(
        x_: torch.Tensor, weight_: torch.Tensor, bias_: torch.Tensor, b_dec_: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values, _, aux_values, _ = _SparseEncode.apply(x_, weight_, bias_, b_dec_, dead.nonzero().squeeze(1), 3, 2)
        return values, aux_values

    for dense_aux_ratio in (0, 10**6):
        monkeypatch.setattr(sae_module, "_DENSE_AUX_RATIO", dense_aux_ratio)
        assert torch.autograd.gradcheck(encode, (x, weight, bias, b_dec))


def test_sparse_decode_passes_a_numerical_gradient_check() -> None:
    torch.manual_seed(42)
    values = torch.rand(7, 4, dtype=torch.double, requires_grad=True)
    indices = torch.randint(10, (7, 4))
    indices[0] = 3  # a row that selects the same latent several times
    decoder = torch.randn(10, 5, dtype=torch.double, requires_grad=True)

    def decode(values_: torch.Tensor, decoder_: torch.Tensor) -> torch.Tensor:
        return _SparseDecode.apply(values_, indices, decoder_)

    assert torch.allclose(decode(values, decoder), torch.einsum("bn,bnd->bd", values, decoder[indices]))
    assert torch.autograd.gradcheck(decode, (values, decoder))


@pytest.mark.parametrize("dense_aux_ratio", [0, 10**6], ids=["gathered-aux", "dense-aux"])
def test_a_latent_in_both_selections_accumulates_both_gradients(
    monkeypatch: pytest.MonkeyPatch, dense_aux_ratio: int
) -> None:
    monkeypatch.setattr(sae_module, "_DENSE_AUX_RATIO", dense_aux_ratio)
    sae = make_sae(num_latents=6, k=6)  # every latent is selected, so dead ones are in both
    x = torch.randn(32, sae.d_in)
    dead = torch.tensor([True, True, False, False, False, False])

    sparse = sae.loss(x, dead_mask=dead, aux_k=2)
    dense = dense_loss(sae, x, dead, 2)

    for ours, reference in zip(
        gradients(sae, sparse["fvu"] + sparse["aux"]),
        gradients(sae, dense["fvu"] + dense["aux"]),
        strict=True,
    ):
        assert torch.allclose(ours, reference, atol=1e-6)
