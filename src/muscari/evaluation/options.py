"""Command-line options of an evaluation, shared by ``muscari eval-retriever`` and training scripts."""

from __future__ import annotations

import argparse
from dataclasses import fields
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder

from ..data import BENCHMARKS
from ..training.caps import FULL, parse_cap
from .plan import EvaluationPlan, evaluate
from .retrieval import METRIC_DEPTH


def _add_reranking(parser: argparse.ArgumentParser, prefix: str) -> None:
    group = parser.add_argument_group("reranking")
    group.add_argument(f"--{prefix}benchmark", choices=sorted(BENCHMARKS), help="a known reranking dataset")
    group.add_argument(f"--{prefix}data-files", nargs="+", help="local reranking data, one candidate per row")
    group.add_argument(f"--{prefix}split", help="split of the benchmark; default: its preset (JQaRA: test)")
    group.add_argument(f"--{prefix}query-column", default="query")
    group.add_argument(f"--{prefix}document-column", default="text")
    group.add_argument(f"--{prefix}label-column", default="label")
    group.add_argument(f"--{prefix}group-column")
    group.add_argument(f"--{prefix}title-column")
    group.add_argument(f"--{prefix}without-title", action="store_true", help="ignore the benchmark's titles")
    group.add_argument(f"--{prefix}max-queries", type=int, default=0, help="queries to sample; 0 uses all of them")


def _add_retrieval(parser: argparse.ArgumentParser, prefix: str) -> None:
    group = parser.add_argument_group("retrieval")
    group.add_argument(f"--{prefix}retrieval", nargs="+", default=[], help="MTEB-layout datasets or directories")
    group.add_argument(f"--{prefix}retrieval-split", default="test")
    group.add_argument(f"--{prefix}max-retrieval-queries", type=int, default=0, help="queries to sample; 0 uses all")
    group.add_argument(f"--{prefix}top-k", type=int, default=100, help="documents kept per query")


def add_evaluation_arguments(parser: argparse.ArgumentParser, *, prefix: str = "") -> None:
    """Add the options of an ``EvaluationPlan``; ``prefix`` keeps them apart from a script's own options."""
    _add_reranking(parser, prefix)
    _add_retrieval(parser, prefix)

    group = parser.add_argument_group("evaluation")
    group.add_argument(
        f"--{prefix}caps",
        nargs="+",
        type=parse_cap,
        default=[FULL],
        help="inference-time caps QUERY/DOCUMENT on the active dimensions, or full",
    )
    group.add_argument(f"--{prefix}batch-size", type=int, default=32)
    group.add_argument(f"--{prefix}chunk-size", type=int, default=1024, help="texts encoded between two scorings")


def plan_from_args(args: argparse.Namespace, *, prefix: str = "") -> EvaluationPlan:
    """The plan that options added by ``add_evaluation_arguments`` with the same ``prefix`` describe.

    Raises:
        SystemExit: if whole-corpus retrieval is asked for with fewer documents kept per query than
            the metrics need; said here, before anything is evaluated.
    """
    attribute = prefix.replace("-", "_")
    values = {field.name: getattr(args, attribute + field.name) for field in fields(EvaluationPlan)}
    plan = EvaluationPlan(**values)
    if plan.retrieval and plan.top_k < METRIC_DEPTH:
        raise SystemExit(f"--{prefix}top-k must be at least {METRIC_DEPTH}, the depth of the metrics.")

    return plan


def evaluate_from_args(
    model: SparseEncoder,
    args: argparse.Namespace,
    *,
    prefix: str = "",
    seed: int = 42,
) -> dict[str, Any]:
    """``evaluate`` with the plan read from command-line options."""
    return evaluate(model, plan_from_args(args, prefix=prefix), seed=seed)
