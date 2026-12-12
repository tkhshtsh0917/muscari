"""Shared pieces of the retriever evaluation tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import apis
import pytest
from tiny import make_rows, write_jsonl

pytest.importorskip("sentence_transformers")


@pytest.fixture(scope="module")
def sparse_eval() -> SimpleNamespace:
    return apis.retrieval_evaluation()


@pytest.fixture
def reranking_file(tmp_path: Path) -> Path:
    rows = [
        {"q_id": f"q{index}", "query": row["anc"], "title": f"題{index}", "text": text, "label": label}
        for index, row in enumerate(make_rows(8, seed=7))
        for text, label in ((row["neg"][0], 0), (row["pos"], 1), (row["neg"][1], 0), (make_rows(1)[0]["pos"], 0))
    ]
    return write_jsonl(tmp_path / "rerank.jsonl", rows)


@pytest.fixture
def retrieval_dir(tmp_path: Path) -> Path:
    rows = make_rows(12, seed=3)
    directory = tmp_path / "corpus-set"
    directory.mkdir()
    corpus = [{"id": f"d{index}", "title": "", "text": row["pos"]} for index, row in enumerate(rows)]
    corpus += [{"id": f"n{index}", "title": "題", "text": row["neg"][0]} for index, row in enumerate(rows)]
    write_jsonl(directory / "corpus.jsonl", corpus)
    write_jsonl(
        directory / "queries.jsonl", [{"id": f"q{index}", "text": row["anc"]} for index, row in enumerate(rows)]
    )
    qrels = [{"query-id": f"q{index}", "corpus-id": f"d{index}", "score": 1 + index % 2} for index in range(10)]
    qrels.append({"query-id": "q10", "corpus-id": "d10", "score": 0})  # never relevant: not evaluated
    write_jsonl(directory / "qrels.jsonl", qrels)
    return directory
