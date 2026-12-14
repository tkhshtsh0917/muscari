# Upgrading from 0.1

0.2 renames arguments, settings and options so that muscari uses the names Sentence Transformers uses for the same thing. Nothing is renamed without a counterpart there or a clash inside muscari, and there are no aliases: code written for 0.1 raises an error at the old name instead of running with a meaning it did not ask for. The full list is in the [changelog](../about/changelog.md).

## Saved models load as they are

A head saved by 0.1, in a model directory or on the Hugging Face Hub, loads in 0.2 without changes: the old setting names in its `config.json` are read under the new ones (`token_chunk` as `chunk_size`, `vocabulary_size` as `embedding_dimension`, `saturate` as `saturation`). The model is saved with the new names the next time it is saved, and from then on it loads only in 0.2 or later: keep a copy saved by 0.1 for anyone who installs 0.1. An exported SAE (`sae.safetensors`, `sae_config.json`) has the same format in both versions.

## Python

Prompts are one mapping, as `SparseEncoder` takes them:

```python
# 0.1
model = build_sparse_encoder(sae, query_prompt="検索クエリ: ", document_prompt="検索文書: ")

# 0.2
model = build_sparse_encoder(sae, prompts={"query": "検索クエリ: ", "document": "検索文書: "})
```

The same holds for `build_vocabulary_encoder`, `build_asymmetric_sae_encoder` and `muscari.evaluation.models.load_model`. In `load_model`, a prompt that is `None` keeps the one the model has, and `""` removes it.

| 0.1 | 0.2 | As in Sentence Transformers |
| --- | --- | --- |
| `SAEPooling(token_chunk=...)` | `chunk_size` | `SpladePooling(chunk_size=...)` |
| `VocabularyPooling(vocabulary_size=...)` | `embedding_dimension` | `SpladePooling(embedding_dimension=...)` |
| `VocabularyPooling(saturate=True / False)`, `build_vocabulary_encoder(saturate=...)` | `saturation="log1p"` / `"none"` | the setting of `SAEPooling` |
| `pool_texts(token_chunk=...)` in `muscari.analysis.probe` | `chunk_size` | |
| `ContrastiveWithDistillation(weight=...)` | `distill_weight` | the option `--distill-weight` |
| `L1Regularizer(model=None)` | `L1Regularizer(model, threshold=None)` | `FlopsLoss(model, threshold)` |
| `WeightWarmup(loss, attribute, share)`, `LossScaleSchedule(..., share=...)` | `warmup_ratio`; `WeightWarmup` also takes `scheduler_type="quadratic"` or `"linear"` | `SpladeRegularizerWeightSchedulerCallback(warmup_ratio=..., scheduler_type=...)` |
| `MatryoshkaCaps(loss, levels, weights)` | `MatryoshkaCaps(loss, caps, cap_weights)` | the options `--train-caps`, `--train-cap-weights` |
| `EvaluationPlan(files=..., queries=..., retrieval_queries=..., chunk=...)` | `data_files`, `max_queries`, `max_retrieval_queries`, `chunk_size` | the options below |
| `rerank(..., chunk=...)`, `retrieve(..., chunk=...)` in `muscari.evaluation` | `chunk_size` | `SpladePooling(chunk_size=...)` |

With a `threshold`, `L1Regularizer` adds nothing for a vector with that many non-zero weights or fewer, which still counts in the mean over the batch, as in `FlopsLoss`; with the default `None` it penalises every vector, as before.

`muscari.analysis.shared_latents` keeps its `query_prompt` and `document_prompt`: they are the texts of the two prompts, not the prompts of a model.

## Command line and scripts

| Command | 0.1 | 0.2 |
| --- | --- | --- |
| `eval-retriever` | `--files`, `--queries`, `--retrieval-queries`, `--chunk` | `--data-files`, `--max-queries`, `--max-retrieval-queries`, `--chunk-size` |
| `examples/train_retriever` | `--eval-files`, `--eval-queries`, `--eval-retrieval-queries`, `--eval-chunk` | `--eval-data-files`, `--eval-max-queries`, `--eval-max-retrieval-queries`, `--eval-chunk-size` |
| `examples/train_retriever` | `--regularizer-warmup`, `--loss-scale-share` | `--regularizer-warmup-ratio`, `--loss-scale-warmup-ratio`, after `warmup_ratio` |
| `import-sae` | `--base-model`, `--column` (repeated) | `--model`, `--columns` (several values) |
| `eval-sae`, `inspect-sae` | `--part` | `--holdout-part` |
| `train-sae`, `import-sae`, `graft-head`; `examples/train_retriever`, `train_sae_head.py`, `train_vocabulary_head.py`, `adapt_bidirectional.py` | `--out` (a directory) | `--out-dir` |

`--out` is left wherever it names a file: `eval-sae`, `eval-retriever`, `probe-sae`, `inspect-sae`, `compare-runs`. The other options of the commands and scripts, the prompt options among them, keep their names.

Options are no longer taken abbreviated, so an old name is not read as the beginning of its new one: `--out` stops with an error where the option is now `--out-dir`, and `--column` where it is now `--columns` (repeated, as in 0.1, it would have kept the last value alone). The error names the old option, or, where the new one is required, says that the new one is missing. Write options in full.

Recipe files in `examples/train_retriever/recipes` use the 0.2 names; a recipe file written for 0.1 with one of the renamed options stops with an error. Finish a run of `examples/train_retriever` with the version that started it: a run started by 0.1 and continued by 0.2 compares only the options whose names are the same in both, so a renamed option that changed would go unnoticed.

## Evaluation results

The sparsity reported next to every metric of `eval-retriever` and `examples/train_retriever`, in `sparse` of `probe-sae` and in `head_report` (the `--diagnose` of `examples/train_retriever`) is under the keys of the sparse evaluators of Sentence Transformers: `l0_query` is `query_active_dims`, `l0_document` is `document_active_dims` (their `corpus_active_dims`; muscari says document throughout) and `flops` is `avg_flops`. The ranking metrics (`ndcg@10`, `mrr@10`, `recall@100`) and the per-query values keep their names, so `compare-runs` reads result files of 0.1 and 0.2 alike. In `probe-sae` the 0.1 keys were `sparse.l0.query`, `sparse.l0.document` and `sparse.flops`, and each masked latent had a `flops`. A script that reads the sparsity of result files of both versions has to accept both names.

Not renamed, because they are other quantities: `l0` of `eval-sae` and `train-sae`, the active latents per token of an SAE, which is what SAE work calls it, and the FLOPS of each pair of kinds of text there; `case_space_fold(tokenizer, vocabulary_size)`, which is the size of a vocabulary, not the dimension of a head.

The settings a training run records (`head_config` in `results.json` of `examples/train_retriever`) use the new names too: `chunk_size`, `embedding_dimension`, `saturation`.

## What stays stable from 1.0

From 1.0.0 the version number says what an upgrade can break. The public interface is the `muscari` command, the packages listed in the [API reference](../reference/api/index.md) with the names it renders, the format of an exported SAE, the format of a saved head, and the options of the scripts in `examples` (not `examples/muscari_ja_data`, a record of how the published models' data was made).

| Change | Version |
| --- | --- |
| a public name, option or file format removed or given another meaning | major |
| a new name, option or setting | minor |
| a name or option deprecated: it still works and warns | minor |
| a new default value of an option, also in `examples` | minor |
| a new major version of a dependency allowed (an upper bound raised) | minor |
| an old version of a dependency no longer allowed (a lower bound raised) | minor |
| a fix that keeps the documented behaviour | patch |

- **Deprecation.** A name or option to be removed warns with a `DeprecationWarning`, or on the command line with a message, for at least one minor release, and is removed only in the next major release. The changelog lists both steps.
- **Defaults.** The names and meanings of options are promised; their default values are not, so that a better setting found later can become the default in a minor release. Each change is in the changelog, and a training run records every option it used in its `options.json`. To get the same run across versions, give the options instead of relying on the defaults.
- **Saved models.** A head saved by a 1.x release loads in every later 1.x release, and an exported SAE keeps its format version. A release that writes an SAE older releases cannot read raises that version, and older releases refuse such an SAE with a message instead of misreading it.
- **Experimental parts** are outside all of this and may change in a minor release: the decoder head with the `llm` extra and `examples/adapt_bidirectional.py`, the SAELens trainer and the conversion of an SAE SAELens wrote, and the values in the recipe files of `examples/train_retriever/recipes` (their options are inside). The documentation marks each.
- **Results.** Scores and the models trained by a recipe are not promised to stay the same across versions, of muscari or of its dependencies.
