"""Step ``sets``: the retrieval sets the runs are scored on, and what the training data must leave out.

    python examples/muscari_ja_data sets DATASETS OUT

DATASETS is ROOT/datasets of the step ``fetch``. Written under OUT, each with corpus.jsonl,
queries.jsonl and qrels.jsonl:

- the six test sets of JMTEB's Japanese retrieval tasks, as the ``mteb`` repositories hold them;
- ``dev-jagov``: 2,000 questions of JaGovFaqs-22k that are not test questions, against all its answers;
- ``dev-ft7``: 200 rows of each of the seven training subsets, against their own passages and
  others of the same subsets, 50,000 in all;
- ``dev-tiny``: 200 questions of dev-jagov against 2,000 of its documents, for the check during
  training (``devtiny.py``).

``keys.json`` lists, for every set and for the test split of JQaRA, the normalised queries and the
pieces (``texts.anchors``) of the documents a model must not be trained on: the relevant ones, or
every document of a small set. The step ``pairs`` drops the training rows whose question is such a
query or whose positive contains such a piece; the rows of dev-ft7 are dropped that way too.
The samples are drawn with seed 42 and do not depend on any training seed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq

from .devtiny import write_dev_tiny
from .texts import FT7, anchors, normalise, read_rows, refuse_existing, write_set

TESTS = {
    "jagovfaqs": "mteb/JaGovFaqsRetrieval",
    "nlp-title-abs": "mteb/NLPJournalTitleAbsRetrieval.V2",
    "nlp-title-intro": "mteb/NLPJournalTitleIntroRetrieval.V2",
    "nlp-abs-intro": "mteb/NLPJournalAbsIntroRetrieval.V2",
    "miracl": "mteb/MIRACLJaRetrievalLite",
    "jacwir": "mteb/JaCWIRRetrievalLite",
}
# Sets small enough that every document counts as one a model must not be trained on.
WHOLE_CORPUS = ("jagovfaqs", "nlp-title-abs", "nlp-title-intro", "nlp-abs-intro", "dev-jagov")
SEED = 42
DEV_FT7_ROWS, DEV_FT7_CORPUS, DEV_JAGOV_QUESTIONS = 200, 50_000, 2_000

Set = tuple[dict[str, str], dict[str, str], dict[str, list[str]]]


def identifier(row: dict[str, object]) -> str:
    """The id of a row of an ``mteb`` set, whichever of the two column names it uses."""
    return str(row["id"] if "id" in row else row["_id"])


def test_set(folder: Path) -> Set:
    """Corpus, queries and judgements of one test set; a title is put in front of its text."""
    corpus = {
        identifier(row): f"{row.get('title') or ''} {row['text']}".strip()
        for row in read_rows(folder / "corpus").to_pylist()
    }
    queries = {identifier(row): str(row["text"]) for row in read_rows(folder / "queries").to_pylist()}
    qrels: dict[str, list[str]] = {}

    for row in read_rows(folder / "qrels").to_pylist():
        if int(row["score"]) > 0:
            qrels.setdefault(str(row["query-id"]), []).append(str(row["corpus-id"]))

    return corpus, queries, qrels


def dev_jagov(datasets: Path, test: Set) -> Set:
    """Questions of JaGovFaqs-22k outside the test set, each judged against the answers with its answer's text."""
    corpus, test_queries, _ = test
    taken = {normalise(text) for text in test_queries.values()}
    by_text: dict[str, list[str]] = {}
    for name, text in corpus.items():
        by_text.setdefault(normalise(text), []).append(name)

    candidates: dict[str, list[str]] = {}
    with (datasets / "matsuxr/JaGovFaqs-22k/data.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            answers = by_text.get(normalise(row["Answer"]))
            if answers and normalise(row["Question"]) not in taken:
                candidates.setdefault(row["Question"], answers)

    chosen = random.Random(SEED).sample(sorted(candidates), DEV_JAGOV_QUESTIONS)
    queries = {f"q{index}": question for index, question in enumerate(chosen)}
    return corpus, queries, {name: candidates[question] for name, question in queries.items()}


def dev_ft7(datasets: Path) -> Set:
    """Held-out rows of the training subsets as a retrieval set; the positive of a row is its one relevant document."""
    generator = random.Random(SEED)
    texts: dict[str, None] = {}  # the documents, in the order they were added
    queries: dict[str, str] = {}
    positives: dict[str, str] = {}
    seen: set[str] = set()
    others: list[str] = []

    for subset in FT7:
        rows = read_rows(datasets / "cl-nagoya/ruri-v3-dataset-ft" / subset, ["anc", "pos", "neg"]).to_pylist()
        held = set(generator.sample(range(len(rows)), DEV_FT7_ROWS))
        for index, row in enumerate(rows):
            if index in held and normalise(row["anc"]) not in seen:
                seen.add(normalise(row["anc"]))
                queries[f"{subset}-{index}"] = row["anc"]
                positives[f"{subset}-{index}"] = row["pos"]
                texts.update(dict.fromkeys([row["pos"], *row["neg"]]))
            elif index % 7 == 0:
                others.append(row["pos"])

    for text in generator.sample(others, len(others)):
        if len(texts) >= DEV_FT7_CORPUS:
            break
        texts[text] = None

    names = {text: f"d{index}" for index, text in enumerate(texts)}
    corpus = {name: text for text, name in names.items()}
    return corpus, queries, {query: [names[text]] for query, text in positives.items()}


def jqara_keys(datasets: Path) -> dict[str, list[str]]:
    """JQaRA's test questions and the passages that answer them."""
    columns = ["question", "text", "title", "label"]
    path = datasets / "hotchpotch/JQaRA/data/test-00000-of-00001.parquet"
    rows = pq.read_table(path, columns=columns).to_pylist()
    answers = [row for row in rows if int(row["label"]) > 0]
    documents = {piece for row in answers for piece in anchors(row["text"])}
    return {"queries": sorted({normalise(row["question"]) for row in rows}), "documents": sorted(documents)}


def keys_of(name: str, parts: Set) -> dict[str, list[str]]:
    """What the leak check compares training rows with: the queries, and the documents not to train on."""
    corpus, queries, qrels = parts
    relevant = corpus if name in WHOLE_CORPUS else {d: corpus[d] for ds in qrels.values() for d in ds if d in corpus}
    return {
        "queries": sorted({normalise(text) for text in queries.values()}),
        "documents": sorted({piece for text in relevant.values() for piece in anchors(text)}),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Write the sets and keys.json; nothing that exists is overwritten."""
    parser = argparse.ArgumentParser(prog="sets", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("datasets", type=Path, help="ROOT/datasets of the step fetch")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    refuse_existing(args.out / "keys.json")

    sets = {name: test_set(args.datasets / repository) for name, repository in TESTS.items()}
    sets["dev-jagov"] = dev_jagov(args.datasets, sets["jagovfaqs"])
    sets["dev-ft7"] = dev_ft7(args.datasets)
    for name, parts in sets.items():
        write_set(args.out / name, *parts)

    keys = {name: keys_of(name, parts) for name, parts in sets.items()}
    keys["jqara"] = jqara_keys(args.datasets)
    (args.out / "keys.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    for name, found in keys.items():
        print(f"keys of {name}: {len(found['queries'])} queries, {len(found['documents'])} documents", flush=True)

    write_dev_tiny(args.out)
