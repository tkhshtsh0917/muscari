#!/usr/bin/env python3
"""Put a sparse retriever's document vectors into OpenSearch or Elasticsearch and search them.

Both are built on Lucene and need a running server:

    pip install opensearch-py   # or elasticsearch
    python examples/search_lucene.py --engine opensearch --url http://localhost:9200 \
        --model tkhshtsh0917/muscari-ja-310m-sae --query-cap 64 --document-cap 256

A document's weights go into one field under the numbers of their dimensions. The clause that searches it scores by
the dot product, so the ranking is the model's own, up to the rounding of the stored weights; the script prints the
exact score next to the engine's. An index that already exists is not touched unless ``--replace`` is given.

Needs the "retrieval" extra and the client of the engine.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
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
FIELD = "sparse"
FIELD_TYPES: dict[str, dict[str, Any]] = {
    "opensearch": {"type": "rank_features"},
    # Elasticsearch leaves out query weights it takes for unimportant unless pruning is turned off
    "elasticsearch": {"type": "sparse_vector", "index_options": {"prune": False}},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--engine", choices=sorted(FIELD_TYPES), required=True)
    parser.add_argument("--url", default="http://localhost:9200", help="address of the server")
    parser.add_argument("--index", default="muscari-documents", help="name of the index")
    parser.add_argument("--replace", action="store_true", help="delete an existing index of that name")
    parser.add_argument("--model", help="SparseEncoder directory or Hub id; with --sae: the base encoder")
    parser.add_argument("--sae", help="directory or Hub repository of an exported SAE, used as an untrained head")
    parser.add_argument("--queries", nargs="+", default=QUERIES)
    parser.add_argument("--documents-file", type=Path, help="one document per line, instead of four examples")
    parser.add_argument("--query-cap", type=int, help="keep the largest weights of a query vector")
    parser.add_argument("--document-cap", type=int, help="keep the largest weights of a document vector")
    parser.add_argument("--top", type=int, default=3, help="hits shown per query")
    parser.add_argument("--device", help="default: chosen by Sentence Transformers")
    return parser


def clause(engine: str, weights: dict[str, float]) -> dict[str, Any]:
    """The query that scores a document by the dot product with ``weights``."""
    if engine == "opensearch":
        return {"neural_sparse": {FIELD: {"query_tokens": weights}}}

    return {"sparse_vector": {"field": FIELD, "query_vector": weights, "prune": False}}


def actions(index: str, documents: torch.Tensor) -> Iterator[dict[str, Any]]:
    """One document per row of ``documents``; its id is its position."""
    for position, pairs in enumerate(keyed_weights(documents)):
        yield {"_index": index, "_id": str(position), FIELD: dict(pairs)}


def connect(engine: str, url: str) -> tuple[Any, Any]:
    """The engine's client and the module with its ``bulk`` helper."""
    if engine == "opensearch":
        from opensearchpy import OpenSearch, helpers

        return OpenSearch(url), helpers

    from elasticsearch import Elasticsearch, helpers

    return Elasticsearch(url), helpers


def build_index(client: Any, helpers: Any, engine: str, index: str, documents: torch.Tensor, replace: bool) -> None:
    """An index with the document vectors, ready to be searched.

    Raises:
        SystemExit: if the index exists and ``replace`` is not set.
    """
    if client.indices.exists(index=index):
        if not replace:
            raise SystemExit(f"the index {index!r} exists already; pass --replace to delete it first")

        client.indices.delete(index=index)

    client.indices.create(index=index, body={"mappings": {"properties": {FIELD: FIELD_TYPES[engine]}}})
    helpers.bulk(client, actions(index, documents))
    client.indices.refresh(index=index)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    lines = args.documents_file.read_text(encoding="utf-8").splitlines() if args.documents_file else DOCUMENTS
    texts = [text for text in lines if text.strip()]
    model = load_model(args.model, sae=args.sae, device=args.device)
    documents = model.encode_document(texts, max_active_dims=args.document_cap).cpu()
    queries = model.encode_query(args.queries, max_active_dims=args.query_cap).cpu()

    client, helpers = connect(args.engine, args.url)
    build_index(client, helpers, args.engine, args.index, documents, args.replace)
    exact = torch.sparse.mm(queries, documents.t()).to_dense()

    for text, pairs, scores in zip(args.queries, keyed_weights(queries), exact, strict=True):
        body = {"size": args.top, "_source": False, "query": clause(args.engine, dict(pairs))}
        hits = client.search(index=args.index, body=body)["hits"]["hits"]
        print(f"\n{text}")
        for rank, hit in enumerate(hits, start=1):
            position = int(hit["_id"])
            print(f"  {rank}. {hit['_score']:8.3f} (exact {scores[position]:8.3f})  {texts[position]}")

    client.close()


if __name__ == "__main__":
    main()
