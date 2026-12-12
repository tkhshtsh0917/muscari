"""Shared pieces of the tests of ``examples/train_retriever``: the package, its data and its arguments."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows, write_jsonl

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


RECIPE_DIR = EXAMPLES / "train_retriever" / "recipes"


@pytest.fixture(scope="module")
def example() -> ModuleType:
    """The recipe package ``examples/train_retriever``, imported as ``train_retriever``."""
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("train_retriever")
    finally:
        sys.path.remove(str(EXAMPLES))


@pytest.fixture
def data(tmp_path: Path) -> tuple[Path, Path]:
    train = write_jsonl(tmp_path / "train.jsonl", make_rows(64))
    candidates = [
        {"q_id": f"q{index}", "query": row["anc"], "text": text, "label": label}
        for index, row in enumerate(make_rows(10, seed=7))
        for text, label in ((row["neg"][0], 0), (row["pos"], 1), (row["neg"][1], 0))
    ]
    return train, write_jsonl(tmp_path / "rerank.jsonl", candidates)


def arguments(
    example: ModuleType, head: str, model: Path, data: tuple[Path, Path], out: Path, *extra: str
) -> argparse.Namespace:
    train, rerank = data
    return example.build_parser().parse_args(
        [
            *("--head", head),
            *("--model", str(model)),
            *("--out-dir", str(out)),
            *("--query-prompt", QUERY_PROMPT),
            *("--document-prompt", DOCUMENT_PROMPT),
            *("--max-seq-length", "32"),
            *("--data-files", str(train)),
            *("--query-column", "anc"),
            *("--positive-column", "pos"),
            *("--negative-column", "neg"),
            *("--max-steps", "3"),
            *("--batch-size", "8"),
            *("--learning-rate", "1e-3"),
            *("--eval-data-files", str(rerank)),
            *("--eval-group-column", "q_id"),
            *("--eval-max-queries", "0"),
            *("--device", "cpu"),
            *extra,
        ]
    )


class _DotLoss(torch.nn.Module):
    """Minus the mean score of each query with its own documents: a loss whose gradient is easy to read."""

    def compute_loss_from_embeddings(
        self, embeddings: list[torch.Tensor], labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        start = torch.zeros((), device=embeddings[0].device)
        return -sum(((embeddings[0] * column).sum(dim=1).mean() for column in embeddings[1:]), start)
