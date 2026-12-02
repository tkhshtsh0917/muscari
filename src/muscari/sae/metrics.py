"""Reconstruction error and the geometric median used to start the decoder bias."""

from __future__ import annotations

import torch


def normalized_mse(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error divided by the squared error of predicting the batch mean of ``target``.

    For a reconstruction this is the fraction of variance unexplained (FVU) of the batch.
    """
    residual = (target - recon).pow(2).sum()
    total = (target - target.mean(dim=0, keepdim=True)).pow(2).sum()
    return residual / total.clamp_min(1e-12)


@torch.no_grad()
def geometric_median(points: torch.Tensor, *, max_iter: int = 100, tol: float = 1e-5) -> torch.Tensor:
    """Geometric median of the rows of ``points`` ``(n, d)`` by Weiszfeld's algorithm.

    The geometric median minimises the sum of Euclidean distances to the rows, which makes it
    less sensitive to a few extreme activations than the mean. Iteration stops when the update
    is smaller than ``tol`` relative to the spread of the data, or after ``max_iter`` rounds.

    Raises:
        ValueError: if ``points`` is not a non-empty matrix.
    """
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("points must be a non-empty (n, d) tensor.")

    points = points.float()
    median = points.mean(dim=0)
    scale = (points - median).norm(dim=1).mean().clamp_min(1e-12)

    for _ in range(max_iter):
        distances = (points - median).norm(dim=1).clamp_min(1e-8 * scale)
        weights = 1.0 / distances
        updated = (weights.unsqueeze(1) * points).sum(dim=0) / weights.sum()

        converged = (updated - median).norm() <= tol * scale
        median = updated
        if converged:
            break

    return median
