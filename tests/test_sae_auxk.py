"""The auxiliary loss on dead latents and the decoder's unit rows."""

from __future__ import annotations

import torch
from support_sae import make_sae
from tiny import grad_of


def test_auxk_trains_only_dead_latents() -> None:
    sae = make_sae()
    dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    dead[30:] = True

    out = sae.loss(torch.randn(32, sae.d_in), dead_mask=dead, aux_k=4)
    out["aux"].backward()

    assert out["aux"].item() > 0
    for gradient in (grad_of(sae.encoder.weight), grad_of(sae.encoder.bias), grad_of(sae.decoder)):
        assert torch.count_nonzero(gradient[~dead]) == 0
        assert torch.count_nonzero(gradient[dead]) > 0


def test_auxk_is_zero_without_dead_latents_or_when_disabled() -> None:
    sae = make_sae()
    x = torch.randn(16, sae.d_in)
    none_dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    some_dead = none_dead.clone()
    some_dead[:5] = True

    assert sae.loss(x, dead_mask=none_dead, aux_k=4)["aux"].item() == 0.0
    assert sae.loss(x, dead_mask=some_dead, aux_k=0)["aux"].item() == 0.0
    assert sae.loss(x)["aux"].item() == 0.0


def test_auxk_uses_at_most_the_available_dead_latents() -> None:
    sae = make_sae()
    dead = torch.zeros(sae.num_latents, dtype=torch.bool)
    dead[:3] = True

    out = sae.loss(torch.randn(16, sae.d_in), dead_mask=dead, aux_k=10)

    assert torch.isfinite(out["aux"])


def test_decoder_gradient_projection_and_renormalisation_keep_unit_rows() -> None:
    sae = make_sae()
    sae.loss(torch.randn(32, sae.d_in))["fvu"].backward()

    sae.remove_parallel_decoder_grad()
    parallel = (grad_of(sae.decoder) * sae.decoder).sum(dim=-1)
    assert torch.allclose(parallel, torch.zeros_like(parallel), atol=1e-6)

    with torch.no_grad():
        sae.decoder.mul_(3.0)
    sae.normalize_decoder()
    assert torch.allclose(sae.decoder.norm(dim=-1), torch.ones(sae.num_latents), atol=1e-6)
