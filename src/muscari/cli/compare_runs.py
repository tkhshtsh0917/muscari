"""``muscari compare-runs``: compare two sets of runs on the same queries, with a paired bootstrap.

Each run is a JSON file written by ``muscari eval-retriever`` or by a training script with
``before`` and ``after`` evaluations (``--stage`` picks one). An arm may have several files, for
example one per training seed.

    muscari compare-runs \\
        --a runs/sae-seed*/results.json --b runs/vocab-seed*/results.json \\
        --task reranking --cap full --metric ndcg@10

Reported: the two means, their difference ``b - a``, a 95% percentile bootstrap interval of the
difference, the two-sided p-value of a paired sign-flip randomization test on the run-averaged
values, and the mean of every run with the spread between the runs of an arm
(``muscari.evaluation.comparison``). Only queries present in every run are compared; how many
were dropped is reported. The resampling uses ``--seed`` and is reproducible.

``--strata`` names a JSON file of ``{"name": [query ids]}``, for example the queries BM25 misses;
the same comparison is then also reported within each named group and within ``others``, the
compared queries in no group.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..evaluation.comparison import RESAMPLES, compare
from ..evaluation.runs import per_query
from .options import command_parser


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser("compare-runs", "Compare two sets of runs on the same queries, with a paired bootstrap.")
    parser.add_argument("--a", nargs="+", required=True, help="result files of the first arm")
    parser.add_argument("--b", nargs="+", required=True, help="result files of the second arm")
    parser.add_argument("--task", default="reranking", help="reranking or retrieval/<dataset>")
    parser.add_argument("--cap", default="full", help="cap label, for example full or 64/400")
    parser.add_argument("--metric", default="ndcg@10")
    parser.add_argument("--stage", choices=["before", "after"], default="after", help="for train_retriever results")
    parser.add_argument(
        "--resample",
        choices=list(RESAMPLES),
        default="runs-and-queries",
        help="what the bootstrap draws; runs are drawn only for an arm with more than one",
    )
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strata", help='JSON file of {"name": [query ids]}: also compare within each group')
    parser.add_argument("--out", help="also write the comparison to this JSON file")
    return parser


def _strata(path: str, runs: list[dict[str, float]]) -> dict[str, set[str]]:
    """The groups of ``path`` and ``others``, the queries of the first run that are in no group.

    Raises:
        ValueError: if the file is not an object of lists, or uses the name ``others``.
    """
    groups = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or not all(isinstance(ids, list) for ids in groups.values()):
        raise ValueError(f'{path} must hold an object of lists: {{"name": [query ids]}}.')
    if "others" in groups:
        raise ValueError(f"{path} names a group 'others', which is kept for the queries in no group.")

    strata = {name: {str(query_id) for query_id in ids} for name, ids in groups.items()}
    strata["others"] = set(runs[0]) - set().union(*strata.values())
    return strata


def _within(runs: list[dict[str, float]], query_ids: set[str]) -> list[dict[str, float]]:
    return [{query_id: value for query_id, value in run.items() if query_id in query_ids} for run in runs]


def run(args: argparse.Namespace) -> dict[str, Any]:
    arms = {
        name: [
            per_query(
                json.loads(Path(file).read_text(encoding="utf-8")),
                task=args.task,
                cap=args.cap,
                metric=args.metric,
                stage=args.stage,
            )
            for file in files
        ]
        for name, files in (("a", args.a), ("b", args.b))
    }
    result: dict[str, Any] = {
        "task": args.task,
        "cap": args.cap,
        "metric": args.metric,
        "runs_a": len(arms["a"]),
        "runs_b": len(arms["b"]),
    }
    settings = {
        "resample": args.resample,
        "resamples": args.resamples,
        "confidence": args.confidence,
        "seed": args.seed,
    }
    result |= compare(arms["a"], arms["b"], **settings)

    if args.strata:
        result["strata"] = {}
        for name, query_ids in _strata(args.strata, arms["a"]).items():
            a, b = _within(arms["a"], query_ids), _within(arms["b"], query_ids)
            shared = set(a[0]).intersection(*a[1:], *b)
            result["strata"][name] = compare(a, b, **settings) if shared else {"queries": 0}

    result["queries_dropped"] = max(len(run) for runs in arms.values() for run in runs) - result["queries"]
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result
