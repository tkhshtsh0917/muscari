#!/usr/bin/env python3
"""Load a sparse retriever, search a few documents, and see which dimensions a match rests on.

The model is any Sentence Transformers ``SparseEncoder``: one saved by
``examples/train_retriever``, a published sparse retriever, or, with ``--sae``, an exported SAE
put on its encoder as an untrained head.

    python examples/use_retriever.py --model runs/retriever/model
    python examples/use_retriever.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k

The model's own prompts are used: ``encode_query`` and ``encode_document`` prepend the prompts
named ``query`` and ``document`` if it has them. A model saved by this project loads without
running code from the model repository; for anything else, read its code before passing
``--trust-remote-code``.

Needs the "retrieval" extra.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch
from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import SpladePooling

from muscari.evaluation.models import load_model
from muscari.heads import VocabularyPooling, head_of

DOCUMENTS = [
    "味噌カツは名古屋の名物で、豚カツに八丁味噌のたれをかけて食べる。",
    "富士山は静岡県と山梨県にまたがる日本一高い山である。",
    "名古屋城は徳川家康が築いた城で、金のしゃちほこで知られる。",
    "ひつまぶしは鰻を刻んでご飯に載せ、三通りの食べ方で味わう名古屋の料理。",
]
QUERIES = ["名古屋の名物料理は？", "日本で一番高い山はどこ？"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--model", help="SparseEncoder directory or Hub id; with --sae: the base encoder")
    parser.add_argument("--sae", help="directory or Hub repository of an exported SAE, used as an untrained head")
    parser.add_argument("--queries", nargs="+", default=QUERIES)
    parser.add_argument("--documents", nargs="+", default=DOCUMENTS)
    parser.add_argument("--top", type=int, default=8, help="dimensions shown per query")
    parser.add_argument("--trust-remote-code", action="store_true", help="run code from the model repository")
    parser.add_argument("--device", help="default: chosen by Sentence Transformers")
    return parser


def explain(model: SparseEncoder, vector: torch.Tensor, top: int) -> str:
    """The largest weights of ``vector``: vocabulary tokens for a vocabulary head, latent ids otherwise."""
    if isinstance(head_of(model, "query"), (VocabularyPooling, SpladePooling)):
        pairs = model.decode(vector, top_k=top)
        return "  ".join(f"{token}:{weight:.2f}" for token, weight in pairs)

    dense = vector.to_dense() if vector.is_sparse else vector
    values, dimensions = dense.topk(top)
    return "  ".join(
        f"#{int(dim)}:{float(value):.2f}" for value, dim in zip(values, dimensions, strict=True) if value > 0
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model = load_model(args.model, sae=args.sae, device=args.device, trust_remote_code=args.trust_remote_code)

    queries = model.encode_query(args.queries, convert_to_sparse_tensor=False)
    documents = model.encode_document(args.documents, convert_to_sparse_tensor=False)
    scores = model.similarity(queries, documents)

    print(f"{model.get_embedding_dimension()} dimensions; active per document:", end=" ")
    print([int((row > 0).sum()) for row in documents])

    for query, vector, row in zip(args.queries, queries, scores, strict=True):
        print(f"\n{query}\n  query terms: {explain(model, vector, args.top)}")

        for rank, index in enumerate(row.argsort(descending=True).tolist(), start=1):
            print(f"  {rank}. {float(row[index]):8.3f}  {args.documents[index]}")


if __name__ == "__main__":
    main()
