# What do you want to do?

A way into the documentation from the task or the problem at hand. Every row names the page to read and, where there is one, the command or the function that does it.

## Get to know sparse retrieval

| You want to | Read | Use |
| --- | --- | --- |
| understand what a sparse vector is and why one would use it | [What is learned sparse retrieval?](../concepts/sparse-retrieval.md) | |
| see how training differs from a dense model's | [Coming from dense models](../concepts/from-dense.md) | |
| choose between the methods | [Methods at a glance](../concepts/methods.md) | |
| search with a trained retriever, ready to use | [The muscari-ja models](../measurements/muscari-ja.md) and their cards on the Hugging Face Hub | `load_model("tkhshtsh0917/muscari-ja-310m-sae")` |
| see one work, with nothing trained | [Quickstart, step 1](quickstart.md#1-search-with-an-sae-nothing-trained) | `examples/use_retriever.py --sae ...` |
| look up a term | [Glossary](../concepts/glossary.md) | |

## Train a retriever

| Your situation | Read | Use |
| --- | --- | --- |
| SPLADE training ends with empty vectors, or with dense ones | [Build a retriever on the vocabulary](../guides/vocabulary-head.md), [what happened here](../measurements/recipes.md) | `build_vocabulary_encoder(shift="auto", fan_out=...)` |
| the encoder is a ModernBERT | the same; plain SPLADE pooling started dense on the ModernBERT encoders tried here | `--head vocab --shift auto --fan-out 16` |
| you do not know which regulariser weight, scale or temperature to take | [Read the start before training](../guides/train-retriever.md#read-the-start-before-training) | `--diagnose ROWS` |
| you want the published settings of a method | [Recipes](../guides/recipes.md) | `@examples/train_retriever/recipes/NAME.args` |
| you have scores from a cross-encoder | [Train a retriever](../guides/train-retriever.md) | `ContrastiveWithDistillation`, `--margin-mse-weight`, `--soft-label-weight` |
| you want the SAE that a published retriever is built on | [Build a retriever on an SAE](../guides/sae-head.md#from-a-published-sae) | `--sae tkhshtsh0917/ruri-v3-pt-310m-sae-65k`, the head of muscari-ja-310m-sae |
| the encoder was saved without its language-model head | [Build a retriever on the vocabulary](../guides/vocabulary-head.md), or an [SAE head](../guides/sae-head.md), which needs none | `muscari graft-head` |
| the vectors must fit a budget | [Evaluate a retriever](../guides/evaluate-retriever.md), [Train a retriever](../guides/train-retriever.md) | `--caps 64/256`, `MatryoshkaCaps` |
| queries must be encoded faster | [A smaller encoder for queries](../guides/query-encoder.md) | `--query-model` |
| punctuation and symbols show up in the vectors | [More options](../guides/train-retriever.md#more-options) | `--noise-tokens mask` |
| the backbone is a decoder language model | [Decoder language models](../guides/decoder-models.md) | the recipe `splare` |
| your encoder, language or data is not the one in the examples | [Use your own encoder](your-encoder.md) | |
| you want the shortest script that trains | [Examples](examples.md) | `examples/train_vocabulary_head.py`, `examples/train_sae_head.py` |

## Work with an SAE

| You want to | Read | Use |
| --- | --- | --- |
| train an SAE on your encoder and your texts | [Train an SAE](../guides/train-sae.md) | `muscari train-sae` |
| know whether an SAE is good enough | [Evaluate and inspect an SAE](../guides/evaluate-sae.md) | `muscari eval-sae`, `muscari probe-sae` |
| use an SAE trained with another tool, or one published for a language model | [Use an SAE trained elsewhere](../guides/import-sae.md) | `muscari import-sae` |
| use the SAE of modernbert-ja-310m that this project publishes, the reference of its earlier measurements | [Build a retriever on an SAE](../guides/sae-head.md#from-a-published-sae) | `build_sparse_encoder("tkhshtsh0917/modernbert-ja-310m-sae-65k")` |
| see what a latent fires on | [Evaluate and inspect an SAE](../guides/evaluate-sae.md) | `muscari inspect-sae` |
| see why two texts match | [Why two texts match](../guides/evaluate-sae.md#why-two-texts-match) | `shared_latents` |
| deal with latents that are active in every text | [Latents that are active everywhere](../guides/evaluate-sae.md#latents-that-are-active-everywhere) | `--masked-latents`, `masked_latents` |
| rank with an SAE and no retrieval training | [Through the encoder's own head](../guides/evaluate-sae.md#through-the-encoders-own-head), [Latent Terms](../concepts/methods.md#latent-terms) | `muscari probe-sae` |
| understand how SAE training works here | [How it works](../design/pipeline.md), [Differences from the sources](../design/differences.md) | |

## Evaluate, compare and search

| You want to | Read | Use |
| --- | --- | --- |
| evaluate any `SparseEncoder`, at several vector sizes | [Evaluate a retriever](../guides/evaluate-retriever.md) | `muscari eval-retriever --caps ...` |
| put a model's vectors into a search engine | [Search with an engine](../guides/search-engine.md) | `examples/search_engine.py`, `examples/search_lucene.py`, `keyed_weights` |
| know whether two models differ, given seeds and queries | [Evaluate a retriever](../guides/evaluate-retriever.md) | `muscari compare-runs` |
| know what this project has measured, and under which conditions | [Measurements](../measurements/index.md) | |
| know what is tested and what is not | [What is verified](../design/verification.md) | |
| find the files a run writes | [Files a run writes](../reference/files.md) | |

## What muscari does not do

- **Build or serve an index.** A model trained here is a Sentence Transformers `SparseEncoder`; index it with your search engine. [Search with an engine](../guides/search-engine.md) shows the step from vectors to Qdrant, OpenSearch and Elasticsearch.
- **Encode queries without a model.** Sentence Transformers has that configuration; muscari adds nothing to it.
- **Train on several GPUs**, or read a dataset in streaming mode.
- **Promise a recipe's results.** A recipe copies a source's settings; the [measurements](../measurements/index.md) say what happened with them here.
