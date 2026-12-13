"""Shared pieces of the steps: how texts are compared, how Parquet files are read, how a retrieval set is written."""

from __future__ import annotations

import json
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# The seven subsets of cl-nagoya/ruri-v3-dataset-ft that the training data and dev-ft7 are drawn from.
FT7 = ("auto-wiki-qa-nemotron", "jaquad", "jsquad", "miracl", "mkqa", "mr-tydi", "quiz-works")
ANCHOR = 60
QUERY_PROMPT, DOCUMENT_PROMPT = "検索クエリ: ", "検索文書: "


def normalise(text: str) -> str:
    """NFKC, lower case, no whitespace: two texts that differ only in width, case or spacing compare equal."""
    return "".join(unicodedata.normalize("NFKC", text).lower().split())


def anchors(text: str) -> list[str]:
    """Pieces of a document by which it is recognised inside another text.

    Two stretches of 60 normalised characters from the middle of the document, so that a title in
    front of it or another cut at its end does not hide it; a shorter document is one piece.
    """
    plain = normalise(text)
    if len(plain) <= ANCHOR:
        return [plain] if plain else []

    starts = {(len(plain) - ANCHOR) // 3, (len(plain) - ANCHOR) // 2}
    return [plain[start : start + ANCHOR] for start in sorted(starts)]


def contains_anchor(text: str, known: set[str]) -> bool:
    """Whether ``text`` is, or contains, a piece that ``anchors`` took from some document."""
    plain = normalise(text)
    if plain in known:
        return True

    return any(plain[start : start + ANCHOR] in known for start in range(len(plain) - ANCHOR + 1))


def read_rows(folder: Path, columns: list[str] | None = None) -> pa.Table:
    """All Parquet files of ``folder``, in the order of their names, as one table.

    Raises:
        SystemExit: the folder has no Parquet file.
    """
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no Parquet file in {folder}")

    return pa.concat_tables([pq.read_table(file, columns=columns) for file in files])


def parquet_files(source: Path | list[Path]) -> list[Path]:
    """The files of a folder in the order of their names, or a list of files as it is."""
    return source if isinstance(source, list) else sorted(source.glob("*.parquet"))


def count_rows(source: Path | list[Path]) -> int:
    """The number of rows over all files of ``source``, from their metadata."""
    return sum(pq.ParquetFile(file).metadata.num_rows for file in parquet_files(source))


def take_rows(source: Path | list[Path], columns: list[str], wanted: set[int]) -> dict[int, dict[str, object]]:
    """The rows whose position, counted over the files in their order, is in ``wanted``.

    ``source`` is a folder, read in the order of its file names, or a list of files. The files are
    read batch by batch, so a source larger than the memory can be picked from.
    """
    ordered = sorted(wanted)
    found: dict[int, dict[str, object]] = {}
    offset = 0

    for file in parquet_files(source):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=20_000, columns=columns):
            first, last = bisect_left(ordered, offset), bisect_left(ordered, offset + batch.num_rows)
            if last > first:
                inside = [index - offset for index in ordered[first:last]]
                found.update(zip(ordered[first:last], batch.take(pa.array(inside)).to_pylist(), strict=True))

            offset += batch.num_rows

    return found


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> int:
    """Write one JSON object per line and return how many were written."""
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

    return count


def write_set(folder: Path, corpus: dict[str, str], queries: dict[str, str], qrels: dict[str, list[str]]) -> None:
    """A retrieval set in the layout muscari reads: corpus.jsonl, queries.jsonl and qrels.jsonl.

    Raises:
        SystemExit: the set exists already.
    """
    if (folder / "qrels.jsonl").exists():
        raise SystemExit(f"{folder} exists already")

    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "corpus.jsonl", ({"id": name, "title": "", "text": text} for name, text in corpus.items()))
    write_jsonl(folder / "queries.jsonl", ({"id": name, "text": text} for name, text in queries.items()))
    judged = ((query, document) for query, documents in qrels.items() for document in documents)
    write_jsonl(folder / "qrels.jsonl", ({"query-id": q, "corpus-id": d, "score": 1} for q, d in judged))
    print(f"{folder.name}: {len(corpus)} documents, {len(queries)} queries", flush=True)


def refuse_existing(*paths: Path) -> None:
    """Stop before any work if one of ``paths`` exists: no step overwrites its outputs.

    Raises:
        SystemExit: one of the paths exists.
    """
    for path in paths:
        if path.exists():
            raise SystemExit(f"{path} exists already")
