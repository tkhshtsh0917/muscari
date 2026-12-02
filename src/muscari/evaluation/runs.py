"""Per-query values of saved evaluation results, aligned across runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def per_query(result: Mapping[str, Any], *, task: str, cap: str, metric: str, stage: str) -> dict[str, float]:
    """``{query_id: value}`` of one run; ``task`` is ``reranking`` or ``retrieval/<dataset>``.

    A result with ``before`` and ``after`` evaluations, as a training script writes, is read
    at ``stage``.

    Raises:
        KeyError: naming the part of the result that is missing.
    """
    if "after" in result or "before" in result:
        result = result[stage]

    section: Any = result
    for key in task.split("/", 1):
        if key not in section:
            raise KeyError(f"The result has no {task!r}; it has {sorted(section)}.")
        section = section[key]

    if cap not in section["per_query"]:
        raise KeyError(f"No cap {cap!r}; the result has {sorted(section['per_query'])}.")

    return {query_id: float(values[metric]) for query_id, values in section["per_query"][cap].items()}


def align_runs(a: Sequence[Mapping[str, float]], b: Sequence[Mapping[str, float]]) -> tuple[torch.Tensor, ...]:
    """The runs of both arms as ``(runs, queries)`` matrices over the queries every run has.

    Raises:
        ValueError: if the runs share no query.
    """
    shared = sorted(set(a[0]).intersection(*a[1:], *b))
    if not shared:
        raise ValueError("The two arms share no query.")

    return tuple(
        torch.tensor([[run[query_id] for query_id in shared] for run in runs], dtype=torch.float64) for runs in (a, b)
    )
