"""Step ``mine``: hard negatives for pairs that have none, from the nearest documents of a dense retriever.

    python examples/muscari_ja_data mine PAIRS POOL OUT --model DIR [--first 30] [--last 100] [--keep 8]

PAIRS has ``anc`` and ``pos`` (the output of the step ``pairs``), POOL has ``text``. Queries and
pool are embedded with the retriever (cl-nagoya/ruri-v3-310m with its prompts, 256 tokens, bfloat16).
For each query the pool documents of rank ``first`` to ``last`` are candidates, without texts equal
to the positive, and ``keep`` of them are drawn at random into ``neg``. The nearest documents are
left out because they are the likeliest to be answers too. One generator with seed 42 runs across
all queries, so the negatives depend on the exact ranks: another GPU or library version can move a
document across rank 30 or 100 and change the draws of the queries after it. Needs a GPU in practice.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .texts import DOCUMENT_PROMPT, QUERY_PROMPT, refuse_existing

SEED = 42


def build_parser() -> argparse.ArgumentParser:
    """The options of the step."""
    parser = argparse.ArgumentParser(prog="mine", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True, help="the dense retriever, a folder or a Hub name")
    parser.add_argument("--first", type=int, default=30)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--limit", type=int, help="mine for the first pairs only")
    parser.add_argument("--device", default="cuda")
    return parser


def embed(model: Any, texts: list[str], prompt: str) -> torch.Tensor:
    """Unit-length embeddings, the longest texts encoded first so that batches are evenly filled."""
    order = sorted(range(len(texts)), key=lambda index: -len(texts[index]))
    vectors = model.encode(
        [texts[index] for index in order],
        prompt=prompt,
        batch_size=256,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    restored = torch.empty_like(vectors)
    restored[torch.tensor(order, device=vectors.device)] = vectors
    return restored


def nearest(queries: torch.Tensor, documents: torch.Tensor, last: int) -> torch.Tensor:
    """Indices of the ``last`` nearest documents of every query, nearest first."""
    found = [(block @ documents.T).topk(last, dim=1).indices.cpu() for block in queries.split(2048)]
    return torch.cat(found)


def draw_negatives(positives: list[str], ranked: list[list[int]], pool: list[str], keep: int) -> list[list[str]]:
    """``keep`` documents of each query's ranked candidates, without its positive, drawn with one generator.

    ``ranked`` holds, for each query, the pool indices of the ranks to draw from, in rank order.
    """
    generator = random.Random(SEED)
    negatives = []
    for positive, row in zip(positives, ranked, strict=True):
        candidates = [pool[index] for index in row if pool[index] != positive]
        negatives.append(generator.sample(candidates, min(keep, len(candidates))))

    return negatives


def main(argv: Sequence[str] | None = None) -> None:
    """Mine the negatives and write OUT; an existing OUT is not overwritten."""
    args = build_parser().parse_args(argv)
    refuse_existing(args.out)
    from sentence_transformers import SentenceTransformer

    pairs = pq.read_table(args.pairs)
    pairs = pairs.slice(0, args.limit) if args.limit else pairs
    pool = pq.read_table(args.pool).column("text").to_pylist()
    model = SentenceTransformer(args.model, device=args.device, model_kwargs={"torch_dtype": torch.bfloat16})
    model.max_seq_length = 256

    documents = embed(model, pool, DOCUMENT_PROMPT)
    ranked = nearest(embed(model, pairs.column("anc").to_pylist(), QUERY_PROMPT), documents, args.last)
    negatives = draw_negatives(pairs.column("pos").to_pylist(), ranked[:, args.first - 1 :].tolist(), pool, args.keep)

    column = pairs.schema.get_field_index("neg")
    mined = pairs.set_column(column, "neg", pa.array(negatives, type=pa.list_(pa.string())))
    unfinished = args.out.with_name(args.out.name + ".writing")
    pq.write_table(mined, unfinished)
    unfinished.rename(args.out)
    print(
        f"wrote {args.out}: {mined.num_rows} rows, pool {len(pool)}, {sum(map(len, negatives))} negatives", flush=True
    )
