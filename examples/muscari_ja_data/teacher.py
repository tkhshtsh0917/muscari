"""Step ``score``: a cross-encoder's raw scores for every query-document pair of a pairs file.

    python examples/muscari_ja_data score IN OUT --model DIR [--max-length 512] [--limit N]

IN has one row per query with a positive and a list of negatives (``anc``, ``pos``, ``neg``): the
ft7 pairs of the step ``pairs``, or the mined pairs of the step ``mine``. OUT has the same rows and
two more columns: ``pos_score`` and ``neg_scores`` (in the order of the negatives), the model's
logits before any sigmoid, in bfloat16 (cl-nagoya/ruri-v3-reranker-310m for the published models).
Pairs are scored once each, longest first, in chunks whose scores are kept under OUT.parts, so a
stopped run continues. The order of the pairs is a total order and its digest is kept with the
chunks: a second run over different pairs stops instead of attaching saved scores to other pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .texts import refuse_existing

Pair = tuple[str, str]


def build_parser() -> argparse.ArgumentParser:
    """The options of the step."""
    parser = argparse.ArgumentParser(prog="score", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True, help="the cross-encoder, a folder or a Hub name")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=100_000, help="pairs scored between two saves")
    parser.add_argument("--limit", type=int, help="score the first rows only")
    parser.add_argument("--device", default="cuda")
    return parser


def distinct_pairs(table: pa.Table) -> list[Pair]:
    """Every (query, document) pair of the file once, the longest first."""
    pairs: set[Pair] = set()
    for query, positive, negatives in zip(
        *(table.column(name).to_pylist() for name in ("anc", "pos", "neg")), strict=True
    ):
        pairs.add((query, positive))
        pairs.update((query, negative) for negative in negatives)

    # The texts break ties: sorted by length alone, pairs of one length would come in the set's order,
    # which changes from one process to the next, and saved chunks would then belong to other pairs.
    return sorted(pairs, key=lambda pair: (-(len(pair[0]) + len(pair[1])), pair[0], pair[1]))


def check_same_pairs(parts: Path, pairs: list[Pair], model: str, max_length: int) -> None:
    """Stop if the chunks under ``parts`` were scored for other pairs, another model or another length.

    Raises:
        SystemExit: the stamp under ``parts`` belongs to other pairs.
    """
    digest = hashlib.sha256(f"{model}\0{max_length}\0".encode())
    for query, document in pairs:
        digest.update(f"{query}\0{document}\0".encode())

    stamp, found = parts / "PAIRS.sha256", digest.hexdigest()
    if stamp.exists() and stamp.read_text(encoding="utf-8").strip() != found:
        raise SystemExit(f"{parts} holds scores of other pairs or another model; move it away first")

    stamp.write_text(found + "\n", encoding="utf-8")


def score(model: Any, pairs: list[Pair], args: argparse.Namespace) -> np.ndarray:
    """The logits of all pairs; finished chunks are read back from ``OUT.parts``."""
    parts = Path(f"{args.out}.parts")
    parts.mkdir(parents=True, exist_ok=True)
    check_same_pairs(parts, pairs, args.model, args.max_length)
    scores = np.empty(len(pairs), dtype=np.float32)
    start = time.time()

    for begin in range(0, len(pairs), args.chunk):
        end = min(begin + args.chunk, len(pairs))
        saved = parts / f"{begin}-{end}.npy"
        if not saved.exists():
            logits = model.predict(pairs[begin:end], batch_size=args.batch_size, activation_fn=torch.nn.Identity())
            np.save(saved, np.asarray(logits, dtype=np.float32))
            print(f"  {end}/{len(pairs)} pairs, {time.time() - start:.0f} s", flush=True)

        scores[begin:end] = np.load(saved)

    return scores


def with_scores(table: pa.Table, of_pair: dict[Pair, float]) -> pa.Table:
    """The table with ``pos_score`` and ``neg_scores`` appended from the scores of its pairs."""
    queries, positives, negatives = (table.column(name).to_pylist() for name in ("anc", "pos", "neg"))
    positive_scores = [of_pair[query, positive] for query, positive in zip(queries, positives, strict=True)]
    negative_scores = [
        [of_pair[query, text] for text in texts] for query, texts in zip(queries, negatives, strict=True)
    ]

    table = table.append_column("pos_score", pa.array(positive_scores, type=pa.float32()))
    return table.append_column("neg_scores", pa.array(negative_scores, type=pa.list_(pa.float32())))


def main(argv: Sequence[str] | None = None) -> None:
    """Score the pairs and write OUT; an existing OUT is not overwritten."""
    args = build_parser().parse_args(argv)
    refuse_existing(args.out)
    from sentence_transformers import CrossEncoder

    table = pq.read_table(args.source)
    table = table.slice(0, args.limit) if args.limit else table
    pairs = distinct_pairs(table)
    print(f"{table.num_rows} rows, {len(pairs)} distinct pairs", flush=True)

    kwargs = {"torch_dtype": torch.bfloat16}
    model = CrossEncoder(args.model, max_length=args.max_length, device=args.device, model_kwargs=kwargs)
    table = with_scores(table, dict(zip(pairs, score(model, pairs, args).tolist(), strict=True)))

    # Written under another name first, so that a waiting process never finds half of it.
    unfinished = args.out.with_name(args.out.name + ".writing")
    pq.write_table(table, unfinished)
    unfinished.rename(args.out)
    print(f"wrote {args.out}: {table.num_rows} rows", flush=True)
