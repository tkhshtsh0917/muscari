"""Step ``assemble``: the training files from the scored pairs of each source.

    python examples/muscari_ja_data assemble OUT FT7 MQA JFWIR

FT7, MQA and JFWIR are outputs of the step ``score`` (``anc``, ``pos``, ``neg``, ``pos_score``,
``neg_scores``, ``source``). Written to OUT, each with four negatives per row drawn at random
(seed 42) and the rows in random order:

- ``mixed.parquet``: 4 parts Wikipedia QA, 3 parts web FAQ, 3 parts web pages, 352,000 rows if the
  sources allow; the teacher's scores are kept but play no part in the draw;
- ``mixed-filtered.parquet``: the same after negatives the teacher scores at least as high as the
  positive, or at 0 or more, were removed; rows left with fewer than four negatives are dropped.
  Its negatives are drawn anew, so its rows differ from those of mixed.parquet; the step
  ``paired`` makes the filtered file the published models were trained on;
- ``ft7.parquet``: the Wikipedia QA rows alone;
- ``stats.json``: rows per source, what the filter removed, the teacher's scores per source, and the
  temperature this rule picks: the smallest of 1, 2, 4, 8 at which the median of the largest
  probability in a row (softmax over the positive and its four negatives) is at most 0.9.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .texts import refuse_existing

SEED = 42
NEGATIVES = 4
PARTS = {"ft7": 4, "mqa": 3, "jfwir": 3}
TOTAL = 352_000
TEMPERATURES = (1.0, 2.0, 4.0, 8.0)
OUTPUTS = ("mixed.parquet", "mixed-filtered.parquet", "ft7.parquet", "stats.json")

Row = dict[str, Any]


def with_four(row: Row, generator: random.Random, filtered: bool) -> Row | None:
    """The row with four of its negatives, or None if it has fewer; ``filtered`` drops likely answers first."""
    scored = list(zip(row["neg"], row["neg_scores"], strict=True))
    scored = [(text, score) for text, score in scored if text != row["pos"]]
    if filtered:
        scored = [(text, score) for text, score in scored if score < row["pos_score"] and score < 0]
    if len(scored) < NEGATIVES:
        return None

    chosen = generator.sample(scored, NEGATIVES)
    return {**row, "neg": [text for text, _ in chosen], "neg_scores": [score for _, score in chosen]}


def source_rows(path: Path, filtered: bool) -> list[Row]:
    """The rows of one scored file with four negatives each, in random order."""
    generator = random.Random(SEED)
    rows = (with_four(row, generator, filtered) for row in pq.read_table(path).to_pylist())
    kept = [row for row in rows if row is not None]
    generator.shuffle(kept)
    return kept


def mixed(sources: dict[str, list[Row]]) -> list[Row]:
    """Rows of the sources in the proportions of PARTS, as many as the scarcest source allows up to TOTAL."""
    unit = min(TOTAL // sum(PARTS.values()), *(len(rows) // PARTS[name] for name, rows in sources.items()))
    rows = [row for name, part in PARTS.items() for row in sources[name][: unit * part]]
    random.Random(SEED).shuffle(rows)
    return rows


def write(path: Path, rows: list[Row]) -> int:
    """Write the rows and return how many there are."""
    pq.write_table(pa.Table.from_pylist(rows), path)
    return len(rows)


def teacher_summary(rows: list[Row]) -> dict[str, Any]:
    """Quantiles of the teacher's scores, and the median of the largest probability at each temperature."""
    positives = np.array([row["pos_score"] for row in rows])
    negatives = np.array([row["neg_scores"] for row in rows])
    logits = np.concatenate([positives[:, None], negatives], axis=1)

    def median_of_largest(temperature: float) -> float:
        """The median over rows of the largest softmax probability at ``temperature``."""
        scaled = logits / temperature
        probabilities = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        return float(np.median((probabilities / probabilities.sum(axis=1, keepdims=True)).max(axis=1)))

    return {
        "rows": len(rows),
        "positive": np.quantile(positives, [0.1, 0.5, 0.9]).round(2).tolist(),
        "negative": np.quantile(negatives, [0.1, 0.5, 0.9]).round(2).tolist(),
        "negative_above_positive": round(float((negatives >= positives[:, None]).mean()), 4),
        "negative_at_0_or_more": round(float((negatives >= 0).mean()), 4),
        "positive_below_0": round(float((positives < 0).mean()), 4),
        "median_largest_probability": {str(t): round(median_of_largest(t), 4) for t in TEMPERATURES},
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Write the training files and stats.json; nothing that exists is overwritten."""
    parser = argparse.ArgumentParser(prog="assemble", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("out", type=Path)
    parser.add_argument("scored", type=Path, nargs=3, metavar="SCORED", help="the scored ft7, mqa and jfwir files")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    refuse_existing(*(args.out / name for name in OUTPUTS))

    paths = dict(zip(PARTS, args.scored, strict=True))
    plain = {name: source_rows(path, filtered=False) for name, path in paths.items()}
    strict = {name: source_rows(path, filtered=True) for name, path in paths.items()}
    rows = mixed(plain)
    stats: dict[str, Any] = {
        "mixed": write(args.out / "mixed.parquet", rows),
        "mixed-filtered": write(args.out / "mixed-filtered.parquet", mixed(strict)),
        "ft7": write(args.out / "ft7.parquet", plain["ft7"]),
        "sources": {name: {"rows": len(plain[name]), "after_filter": len(strict[name])} for name in PARTS},
        "teacher": {name: teacher_summary(found) for name, found in plain.items()},
    }

    stats["teacher"]["mixed, first 2,000 rows"] = teacher_summary(rows[:2000])
    medians = stats["teacher"]["mixed, first 2,000 rows"]["median_largest_probability"]
    stats["teacher_temperature"] = next((t for t in TEMPERATURES if medians[str(t)] <= 0.9), TEMPERATURES[-1])
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
