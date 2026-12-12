"""Exported SAEs at inference: evaluation, fewer latents, JumpReLU and unit-length inputs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from support_export import signed_identity_sae

from muscari import evaluate_sae


def test_evaluation_of_an_exact_sae(tmp_path: Path) -> None:
    sae = signed_identity_sae(tmp_path)
    torch.manual_seed(42)
    activations = torch.randn(1000, 4)
    activations[:, 0] = activations[:, 0].abs() + 0.1  # dimension 0 is always positive

    metrics = evaluate_sae(sae, activations, batch_size=64)

    assert metrics["fvu"] == pytest.approx(0.0, abs=1e-10)
    assert metrics["l0"] == pytest.approx(4.0)  # exactly one of each latent pair fires
    assert metrics["never_fired_frac"] == pytest.approx(1 / 8)  # the "negative x_0" latent
    assert metrics["max_frequency"] == pytest.approx(1.0)  # the "positive x_0" latent
    assert metrics["dense_frac"] == pytest.approx(7 / 8)
    # The average latent fires on l0 / 8 = 50% of the tokens; only the silent one is below 5%.
    assert metrics["rare_frac"] == pytest.approx(1 / 8)
    assert metrics["median_frequency"] == pytest.approx(0.5, abs=0.05)
    assert metrics["eval_tokens"] == 1000


def test_fewer_latents_at_inference_reconstruct_worse(tmp_path: Path) -> None:
    sae = signed_identity_sae(tmp_path)
    x = torch.randn(50, 4)

    assert torch.allclose(sae.decode(sae.encode(x)), x, atol=1e-6)
    assert (sae.encode(x, k=2) > 0).sum(dim=-1).max() <= 2
    assert not torch.allclose(sae.decode(sae.encode(x, k=2)), x, atol=1e-3)


def test_jumprelu_keeps_preactivations_above_each_threshold(tmp_path: Path) -> None:
    sae = signed_identity_sae(tmp_path, threshold=torch.full((8,), 0.5), config={})
    x = torch.tensor([[1.0, 0.4, -0.7, -0.2]])

    features = sae.encode(x)

    assert sae.config["activation"] == "jumprelu"
    assert features.tolist() == [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, pytest.approx(0.7), 0.0]]


@pytest.mark.parametrize("shape", [(0, 4), (10, 5), (4,)])
def test_evaluation_rejects_unusable_activations(tmp_path: Path, shape: tuple[int, ...]) -> None:
    sae = signed_identity_sae(tmp_path)

    with pytest.raises(ValueError):
        evaluate_sae(sae, torch.zeros(shape))


def test_an_sae_of_unit_length_inputs_ignores_the_length_and_gives_it_back(tmp_path: Path) -> None:
    """Features do not depend on the length of the activation; the reconstruction has that length."""
    torch.manual_seed(42)
    sae = signed_identity_sae(tmp_path, d_in=6, config={"k": 6, "normalize_inputs": True})
    plain = signed_identity_sae(tmp_path / "plain", d_in=6, config={"k": 6})
    x = torch.randn(9, 6)
    unit = torch.nn.functional.normalize(x, dim=-1)

    assert sae.normalize_inputs and not plain.normalize_inputs
    assert torch.allclose(sae.encode(3.0 * x), sae.encode(x), atol=1e-6)
    assert torch.allclose(sae.encode(x), plain.encode(unit), atol=1e-6)
    assert torch.allclose(sae.decode(sae.encode(x)), unit, atol=1e-6)
    assert torch.allclose(sae(3.0 * x), 3.0 * x, atol=1e-5)
    assert evaluate_sae(sae, x)["fvu"] < 1e-8
