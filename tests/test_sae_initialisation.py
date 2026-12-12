"""Initialisation of the Top-K SAE, the geometric median and input validation."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from support_sae import make_sae

from muscari import TopKSAE, geometric_median, normalized_mse


def test_initialisation_is_tied_unit_norm_and_scale_calibrated() -> None:
    torch.manual_seed(42)
    sae = TopKSAE(64, 512, 8)

    assert torch.allclose(sae.decoder.norm(dim=-1), torch.ones(512), atol=1e-6)
    cosine = F.cosine_similarity(sae.encoder.weight, sae.decoder, dim=-1)
    assert torch.allclose(cosine, torch.ones(512), atol=1e-5)
    assert torch.count_nonzero(sae.encoder.bias) == 0 and torch.count_nonzero(sae.b_dec) == 0

    probes = F.normalize(torch.randn(2048, 64), dim=-1)
    with torch.no_grad():
        mean_norm = sae(probes).norm(dim=-1).mean().item()
    assert 0.9 < mean_norm < 1.1


def test_b_dec_starts_at_the_geometric_median() -> None:
    sae = make_sae()
    sample = torch.randn(500, sae.d_in) + 3.0
    sae.init_b_dec(sample)

    assert torch.allclose(sae.b_dec, geometric_median(sample), atol=1e-6)


def test_geometric_median_is_the_center_of_symmetric_points() -> None:
    center = torch.tensor([1.0, -2.0, 0.5])
    offsets = torch.randn(50, 3)
    points = torch.cat([center + offsets, center - offsets])

    assert torch.allclose(geometric_median(points), center, atol=1e-4)


def test_geometric_median_resists_an_outlier_that_moves_the_mean() -> None:
    torch.manual_seed(42)
    points = torch.randn(200, 4)
    points[0] = 1e4

    assert geometric_median(points).norm() < 0.5
    assert points.mean(dim=0).norm() > 50


def test_geometric_median_of_collinear_points_is_their_median() -> None:
    points = torch.tensor([[0.0], [1.0], [2.0], [10.0], [100.0]])

    assert torch.allclose(geometric_median(points, max_iter=500, tol=1e-9), torch.tensor([2.0]), atol=1e-3)


def test_geometric_median_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        geometric_median(torch.empty(0, 3))


def test_normalized_mse_is_zero_when_exact_and_one_for_the_batch_mean() -> None:
    target = torch.randn(100, 6) + 2.0

    assert normalized_mse(target, target).item() == 0.0
    assert normalized_mse(target.mean(dim=0, keepdim=True).expand_as(target), target).item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_in": 4, "num_latents": 8, "k": 9},
        {"d_in": 4, "num_latents": 8, "k": 0},
        {"d_in": 0, "num_latents": 8, "k": 1},
        {"d_in": 4, "num_latents": 0, "k": 1},
    ],
)
def test_invalid_sizes_are_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        TopKSAE(**kwargs)
