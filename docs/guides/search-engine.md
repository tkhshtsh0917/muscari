# Search with an engine

A model trained here is a Sentence Transformers `SparseEncoder`, and its vectors are searched the way words are: through an inverted index. Any engine that stores sparse vectors and scores by their dot product returns the model's own ranking. This page takes vectors into Qdrant, which runs inside a Python process for a first try, and then into OpenSearch and Elasticsearch.

[`examples/search_engine.py`](../getting-started/examples.md#search-with-an-engine) does the Qdrant part as one script, and `examples/search_lucene.py` the other two engines.

## From a model to vectors

```python
from muscari.evaluation.models import load_model

model = load_model("runs/retriever/model")  # a SparseEncoder
documents = model.encode_document(texts, max_active_dims=256)  # (documents, dimension), sparse
queries = model.encode_query(["名古屋の名物料理は？"], max_active_dims=64)
```

`load_model` loads a model of muscari without `trust_remote_code`, from a directory or by its id on the Hugging Face Hub ([why](train-retriever.md#with-the-library)); a model whose modules are all part of Sentence Transformers loads with `SparseEncoder(...)` as well. `encode_document` and `encode_query` put the model's prompts before the texts. A vector has one dimension per vocabulary entry or per SAE latent, and a few hundred of them are not zero. `max_active_dims` keeps the largest weights only, the cap of [the evaluation](evaluate-retriever.md); leave it out to keep them all. An untrained SAE head is built with [`build_sparse_encoder`](sae-head.md#from-a-published-sae) and encodes the same way.

## Qdrant

```bash
pip install qdrant-client
```

```python
from qdrant_client import QdrantClient, models

from muscari.heads import keyed_weights


def sparse_vectors(vectors):
    return [
        models.SparseVector(indices=[int(key) for key, _ in pairs], values=[weight for _, weight in pairs])
        for pairs in keyed_weights(vectors)
    ]


client = QdrantClient(":memory:")  # or QdrantClient(path="index"), or QdrantClient(url="http://localhost:6333")
client.create_collection("documents", vectors_config={}, sparse_vectors_config={"sparse": models.SparseVectorParams()})
points = [{"sparse": vector} for vector in sparse_vectors(documents)]
client.upload_collection("documents", vectors=points, ids=range(len(points)), wait=True)

query = sparse_vectors(queries)[0]
hits = client.query_points("documents", query=query, using="sparse", limit=10).points
print([(hit.id, hit.score) for hit in hits])  # the id is the document's position in `texts`
```

- A point holds the indices of the non-zero dimensions and their weights. [`keyed_weights`](../reference/api/heads.md#vectors-for-a-search-engine) reads them from the tensor row by row, largest weight first.
- The score of a hit is the dot product, so the hits are the ranking `model.similarity` gives. The example script compares the two.
- `SparseVectorParams()` leaves Qdrant's IDF modifier off. The modifier multiplies in an IDF computed over the collection, which vectors of term counts need; the weights of a learned sparse model already hold [what an IDF would add](../concepts/sparse-retrieval.md#the-index).
- `":memory:"` and `path=` run the client's own implementation inside the Python process, which is enough to try a model: the client warns above 20,000 points and recommends a server. A server is the engine itself; `semantic_search_qdrant` of Sentence Transformers indexes and searches on one at `localhost:6333` in a single call. With the muscari-ja models a Qdrant 1.20 server returned nearly the results of an exact search (99.3% to 100% of the exact top 10, nDCG@10 within 0.002), in 1.2 to 2.4 milliseconds per query from a Python client on 105,000 to 300,000 documents ([measured](../measurements/muscari-ja.md#two-engines-and-the-whole-query-on-one-machine)).

## OpenSearch and Elasticsearch

Both store the weights of a document in one field, under the numbers of their dimensions, and both can score by the dot product. `keyed_weights` gives the pairs of number and weight. For OpenSearch:

```python
from opensearchpy import OpenSearch, helpers  # pip install opensearch-py

from muscari.heads import keyed_weights

client = OpenSearch("http://localhost:9200")
field = {"type": "rank_features"}
client.indices.create(index="documents", body={"mappings": {"properties": {"sparse": field}}})
actions = [
    {"_index": "documents", "_id": str(position), "sparse": dict(pairs)}
    for position, pairs in enumerate(keyed_weights(documents))
]
helpers.bulk(client, actions)
client.indices.refresh(index="documents")

weights = dict(keyed_weights(queries)[0])
clause = {"neural_sparse": {"sparse": {"query_tokens": weights}}}
body = {"size": 10, "_source": False, "query": clause}
hits = client.search(index="documents", body=body)["hits"]["hits"]
print([(int(hit["_id"]), hit["_score"]) for hit in hits])
```

For Elasticsearch, the client is `Elasticsearch` of the package `elasticsearch`, and two things change, the field and the clause:

```python
field = {"type": "sparse_vector", "index_options": {"prune": False}}
clause = {"sparse_vector": {"field": "sparse", "query_vector": weights, "prune": False}}
```

- **Turn pruning off in Elasticsearch.** By default it leaves out query weights that it takes for unimportant, with thresholds [tuned for its own model](https://www.elastic.co/search-labs/blog/elasticsearch-sparse-vector-query), ELSER.
- **The ranking is nearly the exact one.** With both muscari-ja models on JaGovFaqs, both engines returned 99.9% of the exact top 10, and nDCG@10 was within 0.0004 of an exact search ([measured](../measurements/muscari-ja.md#opensearch-and-elasticsearch)).
- **`rank_features` in OpenSearch is searched exactly.** Its field type `sparse_vector` is [an approximate index](https://docs.opensearch.org/3.5/vector-search/ai-search/neural-sparse-ann/) and was not run here.

[`examples/search_lucene.py`](../getting-started/examples.md#search-with-an-engine) does these steps with either engine and prints the exact score next to the engine's.

## The helper functions of Sentence Transformers

The [helper functions](https://sbert.net/docs/package_reference/sparse_encoder/search_engines.html) of Sentence Transformers index and search in one call. They take every vector as a list of `(name, weight)` pairs, which is what `keyed_weights` returns:

```python
from sentence_transformers.sparse_encoder.search_engines import semantic_search_opensearch

results, seconds, index = semantic_search_opensearch(
    keyed_weights(queries),
    corpus_embeddings_decoded=keyed_weights(documents),
    top_k=10,
    output_index=True,
)
```

!!! warning "`semantic_search_elasticsearch` does not rank by the dot product"
    In Sentence Transformers 6.3 it scores each dimension with Elasticsearch's [saturation function](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-rank-feature-query), weight / (weight + pivot), so its ranking is not the model's. With muscari-ja-310m-sae on JaGovFaqs it returned 84% of the exact top 10, and nDCG@10 fell from 0.729 to 0.724. Use the `sparse_vector` field above.

!!! warning "Not `model.decode` for an SAE head"
    `decode` looks every dimension up in the tokenizer. The dimensions of an SAE head are latents, so each one is named after whatever vocabulary entry has the same number, and a latent beyond the size of the vocabulary gets no name at all. Use `keyed_weights`, which names a dimension by its index. It is right for vocabulary heads too.

`semantic_search_opensearch` creates the same field and sends the same query as the code above, and gave the same results.

## Seismic

This project has run Seismic through the Python package `tuskanny` ([measured](../measurements/muscari-ja.md#two-engines-and-the-whole-query-on-one-machine)). `semantic_search_seismic` of Sentence Transformers takes the same two lists as above but uses another package, `pyseismic-lsr`, and was not run here. For the muscari-ja models Seismic's index was larger than Qdrant's storage in all but one case, up to 15.7 GB against 2.0 GB for the vocabulary model on 300,000 documents, where Seismic was also slower than Qdrant; check the memory before building one.

## As the first stage of a multi-vector model

A sparse index can also pick the candidates for a more accurate model. For [astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), a Japanese multi-vector model, 20 candidates from muscari-ja-310m-sae are enough to keep the accuracy of exact scoring, and 50 candidates with muscari's score added are better than exact scoring: 0.761 against 0.748, the mean nDCG@10 of 11 retrieval tasks at 512 tokens. astilbe's guide [Search a large corpus](https://tkhshtsh0917.github.io/astilbe/guides/first-stage/) has the steps for Qdrant, OpenSearch and Elasticsearch, and the comparison with BM25 and a dense model as the first stage.

## Before indexing

- **A cap on documents sets the size of the index, a cap on queries the number of lists a search reads.** How much accuracy a cap costs depends on the head: in [the measurements here](../measurements/published-sae.md#retrieval) an SAE head kept its accuracy at 64 weights per query and 256 per document, and a vocabulary head lost about 0.02 nDCG@10.
- **Dimensions that are active in most documents make the longest lists.** For an SAE head they can be left out, at search time or in training, with [no loss in one measurement](../measurements/published-sae.md#the-same-latents-in-a-trained-retriever).
- **FLOPS and the number of non-zero weights say how much an exact search has to read**; how long an engine takes also depends on how it prunes its lists. For the muscari-ja models, [a search in Lucene](../measurements/muscari-ja.md#search-time) took 2 to 10 milliseconds per query (mean, k = 100, one processor thread), and encoding a query took 0.1 to 0.3 seconds on the processor of another machine. [On one machine](../measurements/muscari-ja.md#two-engines-and-the-whole-query-on-one-machine), encoding was most of the time of a whole query for every engine.
