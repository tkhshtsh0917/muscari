# Search with an engine

A model trained here is a Sentence Transformers `SparseEncoder`, and its vectors are searched the way words are: through an inverted index. Any engine that stores sparse vectors and scores by their dot product returns the model's own ranking. This page takes vectors into Qdrant, which runs inside a Python process for a first try, and then says what changes for the other engines.

[`examples/search_engine.py`](../getting-started/examples.md#search-with-an-engine) is the whole page as one script.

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

## Elasticsearch, OpenSearch and Seismic

The [helper functions](https://sbert.net/docs/package_reference/sparse_encoder/search_engines.html) of Sentence Transformers for these engines take every vector as a list of `(name, weight)` pairs. For a head on the vocabulary, `model.decode(vectors)` makes that list, with the tokens as names.

!!! warning "Not for an SAE head"
    `decode` looks every dimension up in the tokenizer. The dimensions of an SAE head are latents, so each one is named after whatever vocabulary entry has the same number, and a latent beyond the size of the vocabulary gets no name at all. Use `keyed_weights`, which names a dimension by its index, for any head that is not on the vocabulary. It is right for vocabulary heads too.

```python
from sentence_transformers.sparse_encoder.search_engines import semantic_search_opensearch

from muscari.heads import keyed_weights

results, seconds, index = semantic_search_opensearch(
    keyed_weights(queries),
    corpus_embeddings_decoded=keyed_weights(documents),
    top_k=10,
    output_index=True,
)
```

`semantic_search_elasticsearch` and `semantic_search_seismic` take the same two lists. This project has run the Qdrant path above, and Seismic itself through the Python package `tuskanny` ([measured](../measurements/muscari-ja.md#two-engines-and-the-whole-query-on-one-machine)); `semantic_search_seismic` uses another package, `pyseismic-lsr`, and the calls of this section follow the signatures of Sentence Transformers 6.3 and were not run against a server here. For the muscari-ja models Seismic's index was larger than Qdrant's storage in all but one case, up to 15.7 GB against 2.0 GB for the vocabulary model on 300,000 documents, where Seismic was also slower than Qdrant; check the memory before building one.

## Before indexing

- **A cap on documents sets the size of the index, a cap on queries the number of lists a search reads.** How much accuracy a cap costs depends on the head: in [the measurements here](../measurements/published-sae.md#retrieval) an SAE head kept its accuracy at 64 weights per query and 256 per document, and a vocabulary head lost about 0.02 nDCG@10.
- **Dimensions that are active in most documents make the longest lists.** For an SAE head they can be left out, at search time or in training, with [no loss in one measurement](../measurements/published-sae.md#the-same-latents-in-a-trained-retriever).
- **FLOPS and the number of non-zero weights say how much an exact search has to read**; how long an engine takes also depends on how it prunes its lists. For the muscari-ja models, [a search in Lucene](../measurements/muscari-ja.md#search-time) took 2 to 10 milliseconds per query (mean, k = 100, one processor thread), and encoding a query took 0.1 to 0.3 seconds on the processor of another machine. [On one machine](../measurements/muscari-ja.md#two-engines-and-the-whole-query-on-one-machine), encoding was most of the time of a whole query for every engine.
