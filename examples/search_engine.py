#!/usr/bin/env python3
"""Put a sparse retriever's document vectors into a search engine and search them.

The engine is Qdrant, in memory by default, so nothing has to be installed but its client:

    pip install qdrant-client
    python examples/search_engine.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k
    python examples/search_engine.py --model runs/retriever/model --documents-file passages.txt \
        --queries "名古屋の名物料理は？" --query-cap 64 --document-cap 256

``--path`` keeps the index in a local folder and ``--url`` uses a running Qdrant server; there
the script does not touch a collection that already exists unless ``--replace`` is given. The
model is any Sentence Transformers ``SparseEncoder``, or with ``--sae`` an exported SAE on its
encoder as an untrained head. The engine scores by the dot product, so its ranking is the
model's own; the script checks that against the scores computed without an engine.

Needs the "retrieval" extra and ``qdrant-client``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from muscari.evaluation.models import load_model
from muscari.heads import keyed_weights

DOCUMENTS = [
    "味噌カツは名古屋の名物で、豚カツに八丁味噌のたれをかけて食べる。",
    "富士山は静岡県と山梨県にまたがる日本一高い山である。",
    "名古屋城は徳川家康が築いた城で、金のしゃちほこで知られる。",
    "ひつまぶしは鰻を刻んでご飯に載せ、三通りの食べ方で味わう名古屋の料理。",
]
QUERIES = ["名古屋の名物料理は？", "日本で一番高い山はどこ？"]
COLLECTION = "documents"
FIELD = "sparse"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--model", help="SparseEncoder directory or Hub id; with --sae: the base encoder")
    parser.add_argument("--sae", help="directory or Hub repository of an exported SAE, used as an untrained head")
    parser.add_argument("--query-prompt", help="text put before every query, if the encoder expects one")
    parser.add_argument("--document-prompt", help="text put before every document")
    parser.add_argument("--queries", nargs="+", default=QUERIES)
    parser.add_argument("--documents", nargs="+", default=DOCUMENTS)
    parser.add_argument("--documents-file", type=Path, help="one document per line, instead of --documents")
    parser.add_argument("--query-cap", type=int, help="keep the largest weights of a query vector")
    parser.add_argument("--document-cap", type=int, help="keep the largest weights of a document vector")
    parser.add_argument("--top", type=int, default=3, help="hits shown per query")
    parser.add_argument("--path", help="folder of a local Qdrant index; in memory by default")
    parser.add_argument("--url", help="address of a Qdrant server, for example http://localhost:6333")
    parser.add_argument("--replace", action="store_true", help=f"delete an existing collection named {COLLECTION!r}")
    parser.add_argument("--trust-remote-code", action="store_true", help="run code from the model repository")
    parser.add_argument("--device", help="default: chosen by Sentence Transformers")
    return parser


def sparse_vectors(vectors: torch.Tensor) -> list[Any]:
    """One Qdrant sparse vector per row: the indices of the non-zero dimensions and their weights."""
    from qdrant_client import models

    return [
        models.SparseVector(indices=[int(key) for key, _ in pairs], values=[weight for _, weight in pairs])
        for pairs in keyed_weights(vectors)
    ]


def build_index(client: Any, documents: torch.Tensor, replace: bool = False) -> None:
    """A collection with one sparse vector per document; the point id is the document's position.

    Raises:
        SystemExit: if the collection exists and ``replace`` is not set.
    """
    from qdrant_client import models

    if client.collection_exists(COLLECTION):
        if not replace:
            raise SystemExit(f"the collection {COLLECTION!r} exists already; pass --replace to delete it first")

        client.delete_collection(COLLECTION)

    client.create_collection(COLLECTION, vectors_config={}, sparse_vectors_config={FIELD: models.SparseVectorParams()})
    vectors = [{FIELD: vector} for vector in sparse_vectors(documents)]
    client.upload_collection(COLLECTION, vectors=vectors, ids=range(len(vectors)), wait=True)


def search(client: Any, query: Any, top: int) -> list[tuple[int, float]]:
    """``(document position, score)`` of the best documents; the score is the dot product."""
    hits = client.query_points(COLLECTION, query=query, using=FIELD, limit=top).points
    return [(int(hit.id), float(hit.score)) for hit in hits]


def open_client(path: str | None, url: str | None) -> Any:
    """A Qdrant client: a server at ``url``, a local folder at ``path``, otherwise in memory."""
    from qdrant_client import QdrantClient

    if url:
        return QdrantClient(url=url)

    return QdrantClient(path=path) if path else QdrantClient(":memory:")


def report(
    client: Any, texts: Sequence[str], queries: Sequence[str], vectors: torch.Tensor, exact: torch.Tensor, top: int
) -> None:
    """The engine's hits for every query, and whether they are the ranking of the exact scores."""
    for text, vector, scores in zip(queries, sparse_vectors(vectors), exact, strict=True):
        hits = search(client, vector, top)
        same = [index for index, _ in hits] == scores.topk(top).indices.tolist()
        print(f"\n{text}  ({len(vector.indices)} weights; the engine's ranking is the exact one: {same})")

        for rank, (index, score) in enumerate(hits, start=1):
            print(f"  {rank}. {score:8.3f}  {texts[index]}")


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    lines = args.documents_file.read_text(encoding="utf-8").splitlines() if args.documents_file else args.documents
    texts = [text for text in lines if text.strip()]
    model = load_model(
        args.model,
        sae=args.sae,
        prompts={"query": args.query_prompt, "document": args.document_prompt},
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    documents = model.encode_document(texts, max_active_dims=args.document_cap).cpu()
    queries = model.encode_query(args.queries, max_active_dims=args.query_cap).cpu()

    client = open_client(args.path, args.url)
    build_index(client, documents, replace=args.replace)
    stored = sum(len(pairs) for pairs in keyed_weights(documents))
    print(f"{len(texts)} documents indexed, {stored / len(texts):.0f} weights each on average")

    exact = torch.sparse.mm(queries, documents.t()).to_dense()
    report(client, texts, args.queries, queries, exact, min(args.top, len(texts)))
    client.close()


if __name__ == "__main__":
    main()
