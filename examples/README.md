# Examples

Each script says in its first lines what it shows and how to run it; some need a trained SAE or data of your own. The [examples page](https://tkhshtsh0917.github.io/muscari/getting-started/examples/) of the documentation walks through them.

| Script | What it shows | Needs |
| --- | --- | --- |
| [`train_tiny.py`](train_tiny.py) | `muscari train-sae` and `eval-sae` end to end on a random two-layer BERT; no download, seconds on a CPU | base install |
| [`use_sae.py`](use_sae.py) | an SAE on its own: the latents of every token, the reconstruction error, and how texts compare by their pooled latents | base install |
| [`use_retriever.py`](use_retriever.py) | loading a sparse retriever, searching a few documents and showing the dimensions a query rests on; with `--sae`, an untrained SAE head | `retrieval` |
| [`search_engine.py`](search_engine.py) | indexing a model's document vectors in Qdrant, in memory or on a server, and searching them | `retrieval`, `qdrant-client` |
| [`search_lucene.py`](search_lucene.py) | the same in OpenSearch or Elasticsearch, on a running server; prints the exact score next to the engine's | `retrieval`, `opensearch-py` or `elasticsearch` |
| [`train_sae_head.py`](train_sae_head.py) | the plainest training of an SAE-based retriever | `retrieval` |
| [`train_vocabulary_head.py`](train_vocabulary_head.py) | the same for a SPLADE-style head with SPARSEUP's shift and fan-out | `retrieval` |
| [`train_retriever/`](train_retriever/__init__.py) | the script with every option, run as `python examples/train_retriever`, and [recipes](train_retriever/recipes/README.md) with the published settings of seven methods | `retrieval` |
| [`muscari_ja_data/`](muscari_ja_data/README.md) | how the training files and selection sets of the published muscari-ja models were made, run as `python examples/muscari_ja_data STEP`; a record, outside the public interface | `retrieval`, a GPU for two steps |
| [`adapt_bidirectional.py`](adapt_bidirectional.py) | adapting a decoder language model to bidirectional attention before retrieval training | `llm` |

```bash
python examples/train_tiny.py --trainer topk
python examples/use_sae.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k
python examples/use_retriever.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k
```

Inside this repository's mise environment the Hugging Face Hub is switched to offline mode so that checks never download anything. There, prefix a command that needs the Hub with `mise exec -- env HF_HUB_OFFLINE=0 uv run --frozen --no-sync`.
