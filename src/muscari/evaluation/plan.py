"""What to evaluate: which reranking set, which retrieval sets, under which caps."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder

from ..data import BENCHMARKS, public_name
from ..training.caps import FULL, Cap
from .reranking import rerank
from .reranking_data import reranking_examples
from .retrieval import retrieve
from .retrieval_data import retrieval_data


@dataclass
class EvaluationPlan:
    """Everything ``evaluate`` runs; the fields mirror the options of ``muscari eval-retriever``.

    ``benchmark`` or ``data_files`` selects a reranking set; ``retrieval`` lists MTEB-layout datasets.
    ``max_queries`` and ``max_retrieval_queries`` draw samples of that many queries; 0 uses all.
    """

    benchmark: str | None = None
    data_files: Sequence[str] | None = None
    split: str | None = None
    query_column: str = "query"
    document_column: str = "text"
    label_column: str = "label"
    group_column: str | None = None
    title_column: str | None = None
    without_title: bool = False
    max_queries: int = 0
    retrieval: Sequence[str] = ()
    retrieval_split: str = "test"
    max_retrieval_queries: int = 0
    top_k: int = 100
    caps: Sequence[Cap] = field(default_factory=lambda: [FULL])
    batch_size: int = 32
    chunk_size: int = 1024

    def benchmark_preset(self) -> dict[str, str]:
        return BENCHMARKS.get(self.benchmark or "", {})


def _reranking(model: SparseEncoder, plan: EvaluationPlan, caps: list[Cap], seed: int) -> dict[str, Any]:
    examples = reranking_examples(
        benchmark=plan.benchmark,
        data_files=plan.data_files,
        split=plan.split,
        query_column=plan.query_column,
        document_column=plan.document_column,
        label_column=plan.label_column,
        group_column=plan.group_column,
        title_column=plan.title_column,
        without_title=plan.without_title,
        max_queries=plan.max_queries or None,
        seed=seed,
    )

    started = time.perf_counter()
    result = rerank(model, examples, caps=caps, batch_size=plan.batch_size, chunk_size=plan.chunk_size, seed=seed)
    preset = plan.benchmark_preset()

    result["seconds"] = time.perf_counter() - started
    result["dataset"] = plan.benchmark or "files"
    result["split"] = plan.split or preset.get("split", "test")
    result["titles"] = not plan.without_title and bool(preset.get("title_column") or plan.title_column)
    return result


def _retrieval(model: SparseEncoder, plan: EvaluationPlan, source: str, caps: list[Cap], seed: int) -> Any:
    queries, corpus, qrels = retrieval_data(
        source,
        split=plan.retrieval_split,
        without_title=plan.without_title,
        max_queries=plan.max_retrieval_queries or None,
        seed=seed,
    )

    started = time.perf_counter()
    result = retrieve(
        model,
        queries,
        corpus,
        qrels,
        caps=caps,
        top_k=plan.top_k,
        batch_size=plan.batch_size,
        chunk_size=plan.chunk_size,
    )
    result["seconds"] = time.perf_counter() - started
    return result


def evaluate(model: SparseEncoder, plan: EvaluationPlan, *, seed: int = 42) -> dict[str, Any]:
    """Run every evaluation the plan asks for; empty when it asks for none.

    Returns:
        ``reranking`` and ``retrieval`` (keyed by dataset), each as ``rerank`` and ``retrieve``
        return it, with the time taken in ``seconds``.
    """
    result: dict[str, Any] = {}
    caps = list(dict.fromkeys(plan.caps))

    if plan.benchmark or plan.data_files:
        result["reranking"] = _reranking(model, plan, caps, seed)

    for source in plan.retrieval:
        result.setdefault("retrieval", {})[public_name(source)] = _retrieval(model, plan, source, caps, seed)

    return result


def summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """The averaged metrics of an evaluation, without the per-query values."""
    short: dict[str, Any] = {}

    if "reranking" in result:
        short["reranking"] = result["reranking"]["caps"]
    for name, retrieval in result.get("retrieval", {}).items():
        short.setdefault("retrieval", {})[name] = retrieval["caps"]

    return short
