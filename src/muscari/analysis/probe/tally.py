"""Collect per-query metrics of several rankings and report means and paired gains."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .scoring import ranking_metrics


def mean_and_stderr(values: Sequence[float] | torch.Tensor, name: str) -> dict[str, float]:
    """``{name: mean, name_stderr: standard error}``; the error is 0 for a single value."""
    scores = torch.as_tensor(values, dtype=torch.float64)
    stderr = float(scores.std() / math.sqrt(len(scores))) if len(scores) > 1 else 0.0

    return {name: float(scores.mean()), f"{name}_stderr": stderr}


class Tally:
    """nDCG@k and MRR@k of every named ranking, query by query, in the same query order."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.per_query: dict[str, dict[str, list[float]]] = {}

    def add(self, name: str, scores: torch.Tensor, labels: torch.Tensor) -> None:
        for metric, value in ranking_metrics(scores, labels, self.k).items():
            self.per_query.setdefault(name, {}).setdefault(metric, []).append(value)

    def totals(self, name: str) -> dict[str, float]:
        """Mean and standard error of every metric of the ranking ``name``."""
        totals: dict[str, float] = {}
        for metric, values in self.per_query[name].items():
            totals.update(mean_and_stderr(values, metric))

        return totals

    def recovered(self) -> dict[str, float]:
        """``(spliced - empty) / (original - empty)`` for each metric; NaN when there is no gap."""
        recovered = {}

        for metric in self.per_query["original"]:
            original, empty, spliced = (self.totals(name)[metric] for name in ("original", "empty", "spliced"))
            gap = original - empty
            recovered[metric] = (spliced - empty) / gap if gap else math.nan

        return recovered

    def with_gains(self, name: str, baselines: Mapping[str, str]) -> dict[str, Any]:
        """The ranking ``name`` and, under each key of ``baselines``, its paired gain over that ranking."""
        gains: dict[str, dict[str, float]] = {}

        for key, baseline in baselines.items():
            gains[key] = {}
            for metric, values in self.per_query[name].items():
                gain = (
                    torch.tensor(values, dtype=torch.float64) - torch.tensor(self.per_query[baseline][metric]).double()
                )
                gains[key].update(mean_and_stderr(gain, metric))

        return {**self.totals(name), **gains}

    def hybrid(self, name: str) -> dict[str, Any]:
        """The fused ranking and its paired gain over each of the two rankings it fuses."""
        return self.with_gains(name, {"over_dense": "original", "over_sparse": "plain"})
