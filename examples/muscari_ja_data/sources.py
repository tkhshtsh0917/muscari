"""Step ``pairs``: the training pairs of each source, without the rows the evaluation sets forbid.

    python examples/muscari_ja_data pairs DATASETS SETS OUT [--sources ft7 mqa jfwir]

DATASETS is ROOT/datasets of the step ``fetch``, SETS the output of the step ``sets``. For every
source this writes

- ``OUT/<source>.pairs.parquet`` with ``anc``, ``pos``, ``neg`` (the seven negatives the dataset
  gives for ft7, an empty list for the others) and ``source``;
- ``OUT/<source>.pool.parquet`` with ``text``, for mqa and jfwir: the documents their negatives
  are mined from by the step ``mine``, the positives of the pairs first;
- ``OUT/<source>.leaks.json``: how many rows were dropped because they touch an evaluation set.

The sources: ``ft7``, 150,000 rows of seven subsets of cl-nagoya/ruri-v3-dataset-ft; ``mqa``,
110,000 questions and answers of hpprc/mqa-ja (web FAQ); ``jfwir``, 110,000 synthetic queries and
pages of three files of hotchpotch/JFWIR (web pages). Rows are drawn with seed 42; a question is
kept once per source, compared after normalisation; documents of mqa and jfwir are cut at 2,000
characters.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq

from .leaks import Leaks
from .texts import FT7, count_rows, normalise, read_rows, refuse_existing, take_rows

SEED = 42
ROWS = {"ft7": 150_000, "mqa": 110_000, "jfwir": 110_000}
DRAWN = {"mqa": 400_000, "jfwir": 400_000}  # rows looked at before the filters
POOL = 400_000
CUT = 2_000
JFWIR_FILES = ("train-00000-of-00285", "train-00100-of-00285", "train-00200-of-00285")
SCHEMA = pa.schema(
    [("anc", pa.string()), ("pos", pa.string()), ("neg", pa.list_(pa.string())), ("source", pa.string())]
)

Pair = dict[str, object]


def usable(question: str, positive: str) -> bool:
    """A question of 5 to 200 characters and a positive of at least 20."""
    return 5 <= len(question) <= 200 and len(positive) >= 20


def ft7(datasets: Path, leaks: Leaks, generator: random.Random) -> Iterator[Pair]:
    """Rows of the seven subsets, drawn from those no evaluation set forbids."""
    root = datasets / "cl-nagoya/ruri-v3-dataset-ft"
    allowed: list[tuple[str, int]] = []
    for subset in FT7:
        rows = read_rows(root / subset, ["anc", "pos"]).to_pylist()
        allowed += [(subset, index) for index, row in enumerate(rows) if not leaks.touches(row["anc"], row["pos"])]

    chosen = generator.sample(allowed, min(ROWS["ft7"], len(allowed)))
    for subset in FT7:
        wanted = {index for name, index in chosen if name == subset}
        for row in take_rows(root / subset, ["anc", "pos", "neg"], wanted).values():
            yield {**row, "source": f"ft7/{subset}"}


def first_answer(row: dict[str, object]) -> int:
    """The row of mqa-ja's collection that holds the first answer of a question."""
    return int(cast(list[int], row["pos_ids"])[0])


def mqa_candidates(datasets: Path, generator: random.Random) -> list[tuple[str, str]]:
    """Question and answer of rows drawn from mqa-ja; an answer is a row of its collection."""
    folder = datasets / "hpprc/mqa-ja"
    drawn = set(generator.sample(range(count_rows(folder / "dataset")), DRAWN["mqa"]))
    rows = [row for row in take_rows(folder / "dataset", ["anc", "pos_ids"], drawn).values() if row["pos_ids"]]
    answers = take_rows(folder / "collection", ["text"], {first_answer(row) for row in rows})

    return [(str(row["anc"]), str(answers[first_answer(row)]["text"])[:CUT]) for row in rows]


def jfwir_candidates(datasets: Path, generator: random.Random) -> list[tuple[str, str]]:
    """Synthetic query and page text of rows drawn from three files of JFWIR's cleaned short pages."""
    files = [datasets / "hotchpotch/JFWIR/small_tokens_cleaned" / f"{name}.parquet" for name in JFWIR_FILES]
    drawn = set(generator.sample(range(count_rows(files)), DRAWN["jfwir"]))

    return [(str(row["query"]), str(row["text"])[:CUT]) for row in take_rows(files, ["query", "text"], drawn).values()]


def mined_source(name: str, candidates: list[tuple[str, str]], leaks: Leaks) -> tuple[list[Pair], list[str]]:
    """Pairs of a source whose negatives are mined later, and the documents to mine them from.

    ``candidates`` are in random order; the first that pass the filters become pairs, and the
    documents of the others fill the pool behind the positives, up to ``POOL`` documents.
    """
    pairs: list[Pair] = []
    spare: dict[str, None] = {}
    seen: set[str] = set()

    for question, positive in candidates:
        fresh = normalise(question) not in seen
        if len(pairs) < ROWS[name] and fresh and usable(question, positive) and not leaks.touches(question, positive):
            seen.add(normalise(question))
            pairs.append({"anc": question, "pos": positive, "neg": [], "source": name})
        elif len(positive) >= 20:
            spare[positive] = None

    pool = dict.fromkeys([str(pair["pos"]) for pair in pairs] + list(spare))
    return pairs, list(pool)[:POOL]


def write_pairs(path: Path, pairs: Iterator[Pair]) -> int:
    """Write the pairs in blocks of 10,000 rows and return how many were written."""
    count = 0
    block: list[Pair] = []
    with pq.ParquetWriter(path, SCHEMA) as writer:
        for pair in pairs:
            block.append(pair)
            count += 1
            if len(block) == 10_000:
                writer.write_table(pa.Table.from_pylist(block, schema=SCHEMA))
                block = []

        writer.write_table(pa.Table.from_pylist(block, schema=SCHEMA))

    return count


def write_source(name: str, datasets: Path, sets: Path, out: Path) -> None:
    """The pairs, pool and leak counts of one source; each source starts its own generator with seed 42."""
    leaks, generator = Leaks(sets / "keys.json"), random.Random(SEED)
    pool: list[str] = []
    if name == "ft7":
        count = write_pairs(out / "ft7.pairs.parquet", ft7(datasets, leaks, generator))
    else:
        reader = mqa_candidates if name == "mqa" else jfwir_candidates
        candidates = reader(datasets, generator)
        generator.shuffle(candidates)
        pairs, pool = mined_source(name, candidates, leaks)
        count = write_pairs(out / f"{name}.pairs.parquet", iter(pairs))
        pq.write_table(pa.table({"text": pool}), out / f"{name}.pool.parquet")

    (out / f"{name}.leaks.json").write_text(json.dumps(dict(leaks.dropped), ensure_ascii=False, indent=1))
    print(f"{name}: {count} pairs, pool {len(pool)}, dropped {dict(leaks.dropped)}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the pairs of the chosen sources; nothing that exists is overwritten."""
    parser = argparse.ArgumentParser(prog="pairs", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("datasets", type=Path, help="ROOT/datasets of the step fetch")
    parser.add_argument("sets", type=Path, help="the output of the step sets")
    parser.add_argument("out", type=Path)
    parser.add_argument("--sources", nargs="+", choices=list(ROWS), default=list(ROWS))
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    refuse_existing(*(args.out / f"{name}.pairs.parquet" for name in args.sources))
    for name in args.sources:
        write_source(name, args.datasets, args.sets, args.out)
