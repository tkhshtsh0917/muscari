"""Reranking examples of a known benchmark or of local files."""

from __future__ import annotations

from collections.abc import Sequence

from ..analysis.probe import RerankingExample, group_reranking_rows
from ..data import BENCHMARKS, load_rows


def reranking_examples(
    *,
    benchmark: str | None = None,
    data_files: Sequence[str] | None = None,
    split: str | None = None,
    query_column: str = "query",
    document_column: str = "text",
    label_column: str = "label",
    group_column: str | None = None,
    title_column: str | None = None,
    without_title: bool = False,
    max_queries: int | None = None,
    seed: int = 42,
) -> list[RerankingExample]:
    """Examples of a known benchmark (its preset wins over the column arguments) or of local files.

    With ``max_queries`` a sample of queries is drawn after shuffling the rows with ``seed``; the
    whole split is used otherwise.
    """
    preset = BENCHMARKS.get(benchmark or "", {})
    columns = {
        "query_column": preset.get("query_column", query_column),
        "document_column": preset.get("document_column", document_column),
        "label_column": preset.get("label_column", label_column),
    }
    group = preset.get("group_column", group_column)
    title = None if without_title else preset.get("title_column", title_column)

    rows = load_rows(
        dataset=preset.get("dataset"),
        subsets=None,
        data_files=None if preset else data_files,
        split=split or preset.get("split", "test"),
        column_names=[*columns.values(), *(name for name in (group, title) if name)],
        seed=seed,
    )
    return group_reranking_rows(rows, **columns, group_column=group, title_column=title, max_queries=max_queries)
