"""Reranking examples: one query with its candidate documents and binary labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RerankingExample:
    """One query with its candidate documents; ``labels`` are 1 for relevant and 0 otherwise.

    ``query_id`` identifies the query across runs, so per-query results can be paired.
    """

    query: str
    documents: tuple[str, ...]
    labels: tuple[int, ...]
    query_id: str | None = None


def group_reranking_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    query_column: str,
    document_column: str,
    label_column: str,
    group_column: str | None = None,
    title_column: str | None = None,
    max_queries: int | None = None,
) -> list[RerankingExample]:
    """Group long-format rows, one candidate document per row, into one example per query.

    Rows belong together when they share the value of ``group_column``, or the query text if
    no such column is given; that value becomes the ``query_id``. Queries are taken in order
    of first appearance; with ``max_queries`` only the first ones are kept, so shuffle the rows
    beforehand to draw a sample. Queries without a relevant candidate cannot be scored and are
    left out.

    With ``title_column`` a document is ``"{title} {text}"``, the form the JQaRA evaluator uses.

    Raises:
        ValueError: if a column is missing or no query with a relevant candidate is found.
    """
    key_column = group_column or query_column
    needed = {key_column, query_column, document_column, label_column} | ({title_column} if title_column else set())
    grouped: dict[Any, tuple[str, list[str], list[int]]] = {}

    for row in rows:
        if missing := sorted(needed - set(row)):
            raise ValueError(f"The data has no column {missing}; it has {sorted(row)}.")

        key = row[key_column]
        if key not in grouped:
            if max_queries is not None and len(grouped) >= max_queries:
                continue
            grouped[key] = (str(row[query_column]), [], [])

        document = str(row[document_column])
        if title_column:
            document = f"{row[title_column]} {document}"

        grouped[key][1].append(document)
        grouped[key][2].append(int(row[label_column] > 0))

    examples = [
        RerankingExample(query, tuple(documents), tuple(labels), str(key))
        for key, (query, documents, labels) in grouped.items()
        if any(labels)
    ]
    if not examples:
        raise ValueError("No query with a relevant candidate was found; check the column names.")

    return examples
