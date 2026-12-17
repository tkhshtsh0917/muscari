# Evaluate a retriever

`muscari eval-retriever` evaluates any Sentence Transformers `SparseEncoder`: a model saved by `examples/train_retriever`, an untrained SAE head (`--sae`), or a published sparse retriever. `examples/train_retriever` runs the same evaluation with the options prefixed `--eval-`.

```bash
muscari eval-retriever --model runs/ruri-v3-30m-retriever-trial/model \
  --benchmark jqara --split test \
  --retrieval mteb/MIRACLJaRetrievalLite mteb/JaCWIRRetrievalLite \
  --caps full 64/256 64/128 64/64 --out runs/ruri-v3-30m-retriever-trial/eval.json
```

- Reranking ranks each query's own candidates. For JQaRA a document is `"{title} {text}"`, as in the benchmark's own evaluator (`--without-title` drops the title); all queries of the split are used unless `--max-queries` draws a sample. The `dev` split serves for choosing settings, `test` for the final numbers.
- Retrieval ranks a whole corpus in the MTEB layout (configurations `corpus`, `queries`, `qrels`, or a directory with those three `.jsonl` files) and reports nDCG@10, MRR@10 and recall@100. A set whose id column is named `_id` is read as well. The corpus is streamed through the encoder and merged into a running top-100 per query, so neither the corpus vectors nor the full score matrix are kept.
- `--caps QUERY/DOCUMENT` keeps the largest weights of each vector at inference time; `full` keeps them all. The example uses the grid of the SPARSEUP paper: queries capped at 64 terms, documents at 64, 128, 256 or not at all. Every metric comes with the active dimensions per query and per document and the FLOPS, `sum_j p_q(j) p_d(j)`, under the keys of the sparse evaluators of Sentence Transformers: `query_active_dims`, `document_active_dims` (their `corpus_active_dims`) and `avg_flops`.

Every result also holds the value of each query, keyed by its id. A model whose modules are neither part of Sentence Transformers nor of muscari needs `--trust-remote-code`, which runs code from its repository; read that code first. A model of muscari loads without it: its muscari modules are taken from the installed package, and from 0.1.3 on the flag stays off for everything else in a local directory; from 0.1.4 on the same holds for a model named by its id on the Hub, which is downloaded first. Versions up to 0.1.2 switched it on for such a directory, so load only directories whose files you trust with them.

`muscari compare-runs` compares two arms on the same queries. An arm may have several result files, for example one per training seed. The script reports both means, the mean of every run and the spread between the runs of an arm, the difference, a 95% bootstrap interval and the p-value of a paired sign-flip randomization test. The interval resamples the queries and, for an arm with more than one run, its runs, so it also covers the variation between seeds; with three seeds that part is coarse. `--resample queries` keeps the runs fixed.

```bash
muscari compare-runs \
  --a runs/sae-seed*/results.json --b runs/vocab-seed*/results.json \
  --task reranking --cap full --metric ndcg@10
```

A mean can hide where two models differ. `--strata` takes a JSON file that names groups of query ids, and the same comparison is then also reported within each group and within `others`, the compared queries in no group. A useful split is by whether BM25 finds a relevant document in its top 10: learned sparse and dense models differ most on the queries it misses.

```bash
muscari compare-runs \
  --a runs/dense/results.json --b runs/sae/results.json \
  --task retrieval/faq --strata bm25-missed.json
```

```json
{"bm25-missed": ["q12", "q31", "q57"]}
```

muscari does not run BM25; the ids come from any tool that does. A group with no compared query is reported with `"queries": 0`.
