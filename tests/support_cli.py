"""Shared pieces of the command-line tests: training arguments, data files and small readers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows, write_jsonl

COLUMN_SPECS = [f"anc={QUERY_PROMPT}", f"pos={DOCUMENT_PROMPT}", f"neg={DOCUMENT_PROMPT}"]


def train_arguments(model: Path, data: Path, out: Path, *, trainer: str = "topk") -> list[str]:
    return [
        "train-sae",
        *("--trainer", trainer),
        *("--out-dir", str(out)),
        *("--model", str(model)),
        *("--data-files", str(data)),
        "--columns",
        *COLUMN_SPECS,
        *("--max-seq-length", "32"),
        *("--text-batch-size", "8"),
        *("--num-latents", "128"),
        *("--k", "4"),
        *("--total-tokens", "20000"),
        *("--batch-tokens", "128"),
        *("--buffer-tokens", "512"),
        *("--eval-tokens", "1000"),
        *("--dead-after-tokens", "2000"),
        *("--holdout-pct", "10"),
        *("--device", "cpu"),
    ]


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    return write_jsonl(tmp_path / "rows.jsonl", make_rows(300))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
