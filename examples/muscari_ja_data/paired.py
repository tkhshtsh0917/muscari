"""Step ``paired``: the false-negative filter on the very rows of mixed.parquet, as the published models used it.

    python examples/muscari_ja_data paired MIXED OUT FT7 MQA JFWIR

MIXED is mixed.parquet of the step ``assemble``; FT7, MQA and JFWIR are the scored files it was
made from. Written to OUT, in the order of MIXED and without the rows the filter leaves with fewer
than four distinct negatives:

- ``mixed-same-rows.parquet``: those rows as they are in MIXED;
- ``mixed-same-rows-filtered.parquet``: the same rows; a negative the teacher scores at least as
  high as the positive, or at 0 or more, is replaced, in its place, by another negative of the
  row's scored file that passes, drawn with a generator seeded by the row's query and positive.
  The published muscari-ja models were trained on this file;
- ``paired.json``: rows kept, dropped and changed, and negatives replaced, per source.

Both files have the same rows in the same order, so a run on one differs from a run on the other
by the filter alone. Files are read in batches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .texts import refuse_existing

NEGATIVES = 4
BATCH = 2_000
OUTPUTS = ("mixed-same-rows.parquet", "mixed-same-rows-filtered.parquet", "paired.json")

Row = dict[str, Any]
Negatives = list[tuple[str, float]]


def digest(*texts: str) -> bytes:
    """A short digest of texts, joined with NUL."""
    return hashlib.blake2b("\x00".join(texts).encode("utf-8"), digest_size=12).digest()


def rows_of(path: Path) -> Iterator[Row]:
    """The rows of a Parquet file, read batch by batch."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH):
        yield from batch.to_pylist()


def passing(row: Row) -> Negatives:
    """The negatives of a scored row that the filter of the step ``assemble`` keeps, with their scores."""
    scored = zip(row["neg"], row["neg_scores"], strict=True)
    return [(text, score) for text, score in scored if text != row["pos"] and score < row["pos_score"] and score < 0]


def instance(text: str, score: float) -> bytes:
    """A negative as it stands in a row: its text with the score it has there."""
    return digest(text, repr(float(score)))


def filtered_negatives(key: bytes, chosen: list[bytes], row: Row) -> Negatives | None:
    """The four negatives of a row after the filter, None if nothing changes; ``chosen`` are those of MIXED.

    Raises:
        ValueError: fewer than four distinct negatives of the row pass.
    """
    pairs = passing(row)
    if len({text for text, _ in pairs}) < NEGATIVES:
        raise ValueError("fewer than four distinct negatives pass")

    passed = {instance(text, score): (text, score) for text, score in pairs}
    if all(name in passed for name in chosen):
        return None

    # One spare per text that is not kept, so that a replacement never repeats a negative of the row.
    taken = {passed[name][0] for name in chosen if name in passed}
    spare = []
    for _, (text, score) in sorted(passed.items()):
        if text not in taken:
            taken.add(text)
            spare.append((text, score))

    random.Random(int.from_bytes(key, "big")).shuffle(spare)
    return [passed[name] if name in passed else spare.pop() for name in chosen]


def waiting_rows(mixed: Path) -> dict[bytes, list[tuple[int, list[bytes]]]]:
    """The rows of MIXED by the digest of their query and positive: their index and their negatives."""
    waiting: dict[bytes, list[tuple[int, list[bytes]]]] = {}
    for index, row in enumerate(rows_of(mixed)):
        chosen = [instance(text, score) for text, score in zip(row["neg"], row["neg_scores"], strict=True)]
        waiting.setdefault(digest(row["anc"], row["pos"]), []).append((index, chosen))

    return waiting


def plan(mixed: Path, sources: list[Path]) -> tuple[set[int], dict[int, Negatives], dict[str, Counter[str]]]:
    """The rows of MIXED to drop, the new negatives of the rows that change, and the counts per source.

    Raises:
        SystemExit: a row of MIXED is not found in the scored files.
    """
    waiting = waiting_rows(mixed)
    dropped: set[int] = set()
    changed: dict[int, Negatives] = {}
    counts: dict[str, Counter[str]] = {}

    for row in (row for source in sources for row in rows_of(source)):
        key = digest(row["anc"], row["pos"])
        mined = {instance(text, score) for text, score in zip(row["neg"], row["neg_scores"], strict=True)}
        # Two rows may share a query and its positive; the negatives say which one this is.
        match = next((entry for entry in waiting.get(key, []) if set(entry[1]) <= mined), None)
        if match is None:
            continue

        waiting[key].remove(match)
        index, chosen = match
        count = counts.setdefault(str(row["source"]), Counter())
        try:
            new = filtered_negatives(key, chosen, row)
        except ValueError:
            dropped.add(index)
            count["dropped"] += 1
            continue

        count["kept"] += 1
        if new is not None:
            changed[index] = new
            count["changed"] += 1
            count["negatives_replaced"] += sum(instance(text, score) not in chosen for text, score in new)

    unmatched = sum(len(entries) for entries in waiting.values())
    if unmatched:
        raise SystemExit(f"{unmatched} rows of {mixed} were not found in the scored files")

    return dropped, changed, counts


def write_pair(mixed: Path, out: Path, dropped: set[int], changed: dict[int, Negatives]) -> int:
    """Write the two files batch by batch and return their number of rows."""
    source = pq.ParquetFile(mixed)
    plain = pq.ParquetWriter(out / OUTPUTS[0], source.schema_arrow)
    strict = pq.ParquetWriter(out / OUTPUTS[1], source.schema_arrow)
    index = written = 0

    for batch in source.iter_batches(batch_size=BATCH):
        kept, altered = [], []
        for row in batch.to_pylist():
            if index not in dropped:
                new = changed.get(index)
                kept.append(row)
                altered.append(
                    row if new is None else {**row, "neg": [t for t, _ in new], "neg_scores": [s for _, s in new]}
                )
            index += 1

        plain.write_table(pa.Table.from_pylist(kept, schema=source.schema_arrow))
        strict.write_table(pa.Table.from_pylist(altered, schema=source.schema_arrow))
        written += len(kept)

    plain.close()
    strict.close()
    return written


def main(argv: Sequence[str] | None = None) -> None:
    """Write the two files and paired.json; nothing that exists is overwritten."""
    parser = argparse.ArgumentParser(prog="paired", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("scored", type=Path, nargs=3, metavar="SCORED", help="the scored ft7, mqa and jfwir files")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    refuse_existing(*(args.out / name for name in OUTPUTS))

    dropped, changed, counts = plan(args.mixed, list(args.scored))
    rows = write_pair(args.mixed, args.out, dropped, changed)
    stats = {"rows": rows, "dropped": len(dropped), "changed": len(changed), "sources": counts}
    (args.out / OUTPUTS[2]).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
