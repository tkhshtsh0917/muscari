"""Compare two sets of runs on the same queries: paired bootstrap interval and randomization test.

Each arm is a list of runs, ``{query_id: value}`` each, for example one per training seed.
The interval resamples the queries and, when an arm has more than one run, also the runs of
each arm, so that it covers the variation between training seeds as well as between queries.
With few runs that part is coarse: three seeds give only ten distinct resamples of an arm.
``resample="queries"`` keeps the runs fixed; its interval describes these particular runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .runs import align_runs

RESAMPLES = ("runs-and-queries", "queries")


def _run_weights(values: torch.Tensor, count: int, resample: str, generator: torch.Generator) -> torch.Tensor:
    """``(count, runs)`` averaging weights: resampled runs, or every run once."""
    runs = values.shape[0]
    if resample == "queries" or runs == 1:
        return torch.full((count, runs), 1.0 / runs, dtype=torch.float64)

    picks = torch.randint(runs, (count, runs), generator=generator)
    weights = torch.full(picks.shape, 1.0 / runs, dtype=torch.float64)
    return torch.zeros(count, runs, dtype=torch.float64).scatter_add_(1, picks, weights)


def _spread(values: torch.Tensor) -> float:
    return float(values.mean(dim=1).std()) if values.shape[0] > 1 else 0.0


def _bootstrap(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    resample: str,
    resamples: int,
    seed: int,
) -> tuple[torch.Tensor, int]:
    """Bootstrap means of ``b - a``, and how many sign flips were at least as extreme as observed."""
    queries = values_a.shape[1]
    differences = values_b.mean(dim=0) - values_a.mean(dim=0)
    observed = float(differences.mean())
    generator = torch.Generator().manual_seed(seed)
    means = torch.empty(resamples, dtype=torch.float64)
    extreme = 0

    for start in range(0, resamples, 1000):
        count = min(1000, resamples - start)
        weights_b = _run_weights(values_b, count, resample, generator)
        weights_a = _run_weights(values_a, count, resample, generator)
        resampled = weights_b @ values_b - weights_a @ values_a

        picks = torch.randint(queries, (count, queries), generator=generator)
        means[start : start + count] = resampled.gather(1, picks).mean(dim=1)

        signs = torch.randint(0, 2, (count, queries), generator=generator, dtype=torch.float64) * 2 - 1
        flipped = (signs * differences).mean(dim=1)
        extreme += int((flipped.abs() >= abs(observed) - 1e-12).sum())

    return means, extreme


def compare(
    a: Sequence[Mapping[str, float]],
    b: Sequence[Mapping[str, float]],
    *,
    resample: str = "runs-and-queries",
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired comparison of ``b - a``; each arm is a list of runs, ``{query_id: value}`` each.

    The interval is a percentile bootstrap. ``"runs-and-queries"`` draws, for every resample,
    the runs of each arm with replacement and the queries with replacement; ``"queries"``
    keeps the runs and draws only queries. The p-value flips the sign of each query's
    difference of run-averaged values at random and counts how often the mean is at least as
    far from zero as the one observed (with the observed statistic included, so it is never
    zero); it treats the runs as given.

    Raises:
        ValueError: if the arms share no query or ``resample`` is unknown.
    """
    if resample not in RESAMPLES:
        raise ValueError(f"Unknown resample: {resample!r}.")

    values_a, values_b = align_runs(a, b)
    differences = values_b.mean(dim=0) - values_a.mean(dim=0)
    means, extreme = _bootstrap(values_a, values_b, resample, resamples, seed)

    tail = (1 - confidence) / 2
    low, high = torch.quantile(means, torch.tensor([tail, 1 - tail], dtype=torch.float64)).tolist()

    return {
        "queries": values_a.shape[1],
        "mean_a": float(values_a.mean()),
        "mean_b": float(values_b.mean()),
        "run_means_a": values_a.mean(dim=1).tolist(),
        "run_means_b": values_b.mean(dim=1).tolist(),
        "run_std_a": _spread(values_a),
        "run_std_b": _spread(values_b),
        "difference": float(differences.mean()),
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "resample": resample if max(values_a.shape[0], values_b.shape[0]) > 1 else "queries",
        "p_value": (extreme + 1) / (resamples + 1),
        "b_better": int((differences > 0).sum()),
        "a_better": int((differences < 0).sum()),
    }
