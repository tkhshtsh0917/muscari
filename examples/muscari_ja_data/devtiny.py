"""dev-tiny: a small retrieval set for the check before and after each training run, written by the step ``sets``.

200 questions of dev-jagov with their answers and 2,000 other answers (seed 42). It only shows that
a run trained; nothing is selected on it. It is read back from the files of dev-jagov, as it was in 2026-12.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .texts import write_set

QUESTIONS, OTHERS, SEED = 200, 2_000, 42


def read(path: Path) -> list[dict[str, str]]:
    """The rows of a JSON Lines file."""
    # Split on "\n" only: str.splitlines also breaks on U+2028 and the like, which occur inside the texts.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def write_dev_tiny(sets: Path) -> None:
    """Write ``sets/dev-tiny`` from ``sets/dev-jagov``."""
    source, generator = sets / "dev-jagov", random.Random(SEED)
    corpus = {row["id"]: row["text"] for row in read(source / "corpus.jsonl")}
    queries = {row["id"]: row["text"] for row in read(source / "queries.jsonl")}
    qrels: dict[str, list[str]] = {}
    for row in read(source / "qrels.jsonl"):
        qrels.setdefault(row["query-id"], []).append(row["corpus-id"])

    chosen = generator.sample(sorted(queries), QUESTIONS)
    kept = {document for query in chosen for document in qrels[query]} | set(generator.sample(sorted(corpus), OTHERS))
    write_set(
        sets / "dev-tiny",
        {name: corpus[name] for name in sorted(kept)},
        {query: queries[query] for query in chosen},
        {query: qrels[query] for query in chosen},
    )
