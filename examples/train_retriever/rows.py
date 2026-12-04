"""Training rows: query, positive, hard negatives and, when distilling, the teacher's scores."""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset

from .loss import uses_teacher


def normalise_query(text: str) -> str:
    """The form in which queries are compared with ``--exclude-queries``: NFKC, without outer spaces."""
    return unicodedata.normalize("NFKC", text).strip()


def excluded_queries(files: Sequence[str] | None) -> set[str]:
    """The queries listed one per line in ``files``, normalised; empty lines are ignored."""
    queries: set[str] = set()
    for file in files or []:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                queries.add(normalise_query(line))

    return queries


def _as_list(cell: Any) -> list[Any]:
    return [cell] if isinstance(cell, (str, int, float)) else list(cell or [])


def _texts(cell: Any) -> list[str]:
    return [text for text in _as_list(cell) if isinstance(text, str) and text]


def _as_logit(score: float, probabilities: bool) -> float:
    """A teacher's score as a logit; probabilities are clamped to [1e-4, 1 - 1e-4] first."""
    if not probabilities:
        return float(score)

    probability = min(max(float(score), 1e-4), 1 - 1e-4)
    return math.log(probability / (1 - probability))


def _row(row: Mapping[str, Any], args: argparse.Namespace, count: int, distill: bool) -> dict[str, Any] | None:
    """One training example from ``row``, or ``None`` when a field is missing."""
    query = _texts(row.get(args.query_column))[:1]
    positive = _texts(row.get(args.positive_column))[:1]
    negatives = _as_list(row.get(args.negative_column)) if count else []
    scores = _as_list(row.get(args.negative_score_column)) if distill else [None] * len(negatives)

    if distill and (len(scores) != len(negatives) or row.get(args.positive_score_column) is None):
        return None

    kept = [(text, score) for text, score in zip(negatives, scores, strict=True) if isinstance(text, str) and text]
    if not query or not positive or len(kept) < count:
        return None

    example: dict[str, Any] = {"anchor": query[0], "positive": positive[0]}
    for index, (text, _) in enumerate(kept[:count]):
        example[f"negative_{index + 1}"] = text

    if distill:
        teacher = [_as_list(row[args.positive_score_column])[0], *(score for _, score in kept[:count])]
        example["label"] = [_as_logit(score, args.teacher_probabilities) for score in teacher]

    return example


def training_rows(rows: Iterable[Mapping[str, Any]], args: argparse.Namespace) -> Dataset:
    """Rows of ``anchor``, ``positive`` and ``negative_1..n``, with ``label`` when distilling.

    Rows that lack a field, or have fewer negatives than ``--negatives``, are skipped, and so are
    rows whose query is listed in ``--exclude-queries``, which keeps evaluation queries out of the
    training data; how many of each is printed. With
    ``--distill-weight`` every row also needs the teacher's scores; ``label`` then holds them in
    the order positive, negative 1, ..., as logits.
    """
    wanted = args.max_steps * args.batch_size * args.gradient_accumulation
    excluded = excluded_queries(args.exclude_queries)
    count = args.negatives if args.negative_column else 0
    distill = uses_teacher(args)
    if distill and not (count and args.positive_score_column and args.negative_score_column):
        raise SystemExit("A loss on the teacher's scores needs --negative-column and both score columns.")

    examples: list[dict[str, Any]] = []
    skipped = {"incomplete": 0, "excluded": 0}
    for row in rows:
        example = _row(row, args, count, distill)
        if example is None:
            skipped["incomplete"] += 1
        elif excluded and normalise_query(example["anchor"]) in excluded:
            skipped["excluded"] += 1
        else:
            examples.append(example)

        if len(examples) >= wanted:
            break

    # Printed so that a file whose rows mostly lack a field, or have too few negatives, is noticed.
    print(json.dumps({"training_rows": {"kept": len(examples), **skipped}}), flush=True)
    if not examples:
        raise SystemExit("No training row has the requested columns.")

    return Dataset.from_list(examples)
