"""Reranking datasets that the commands know how to read by name."""

from __future__ import annotations

BENCHMARKS = {
    "jqara": {
        "dataset": "hotchpotch/JQaRA",
        "split": "test",
        "query_column": "question",
        "document_column": "text",
        "label_column": "label",
        "group_column": "q_id",
        "title_column": "title",
    },
}
