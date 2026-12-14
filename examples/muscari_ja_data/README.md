# The data of the muscari-ja models

These steps made the training files and the selection sets of the published retrievers [muscari-ja-310m-sae](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-sae) and [muscari-ja-310m-vocab](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-vocab). How the models were then trained and chosen is on the measurement page [The muscari-ja models](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/).

This folder is a record, not part of muscari's public interface: its commands, options and outputs may change in any release. It needs the `retrieval` extra; the steps `mine` and `score` need a GPU in practice.

## The steps

Run a step as `python examples/muscari_ja_data STEP [options]`; `STEP --help` describes its options. With `ROOT` a folder for the downloads and `WORK` one for the outputs:

```bash
python examples/muscari_ja_data fetch "$ROOT"
python examples/muscari_ja_data sets "$ROOT/datasets" "$WORK/sets"
python examples/muscari_ja_data pairs "$ROOT/datasets" "$WORK/sets" "$WORK/data"
for source in mqa jfwir; do
  python examples/muscari_ja_data mine \
    "$WORK/data/$source.pairs.parquet" \
    "$WORK/data/$source.pool.parquet" \
    "$WORK/data/$source.mined.parquet" \
    --model "$ROOT/models/cl-nagoya/ruri-v3-310m"
  python examples/muscari_ja_data score \
    "$WORK/data/$source.mined.parquet" \
    "$WORK/data/$source.scored.parquet" \
    --model "$ROOT/models/cl-nagoya/ruri-v3-reranker-310m"
done
python examples/muscari_ja_data score \
  "$WORK/data/ft7.pairs.parquet" \
  "$WORK/data/ft7.scored.parquet" \
  --model "$ROOT/models/cl-nagoya/ruri-v3-reranker-310m"
python examples/muscari_ja_data assemble \
  "$WORK/train" \
  "$WORK/data/ft7.scored.parquet" \
  "$WORK/data/mqa.scored.parquet" \
  "$WORK/data/jfwir.scored.parquet"
python examples/muscari_ja_data paired \
  "$WORK/train/mixed.parquet" \
  "$WORK/train" \
  "$WORK/data/ft7.scored.parquet" \
  "$WORK/data/mqa.scored.parquet" \
  "$WORK/data/jfwir.scored.parquet"
```

| Step | What it makes |
| --- | --- |
| `fetch` | the models and datasets of [`revisions.py`](revisions.py), each at the commit it was read at on 2026-12-05, about 12 GB |
| `sets` | the six test sets of JMTEB's Japanese retrieval tasks; the selection sets `dev-jagov` (2,000 questions of JaGovFaqs-22k outside its test set) and `dev-ft7` (200 held-out rows of each of the seven training subsets, against 50,000 passages); `dev-tiny` (200 questions of dev-jagov against 2,000 of its documents), checked before and after each run; `keys.json`, the queries and pieces of documents the training data must not contain, JQaRA's test split included |
| `pairs` | the pairs of three sources without the rows that touch a set: 150,000 rows of seven subsets of cl-nagoya/ruri-v3-dataset-ft (`ft7`, Wikipedia QA, which come with seven negatives), and 110,000 each of hpprc/mqa-ja (`mqa`, web FAQ) and hotchpotch/JFWIR (`jfwir`, web pages), with the documents to mine their negatives from |
| `mine` | eight negatives per mqa and jfwir pair, drawn from ranks 30 to 100 of cl-nagoya/ruri-v3-310m |
| `score` | the scores of cl-nagoya/ruri-v3-reranker-310m for every pair: the teacher |
| `assemble` | `mixed.parquet`, 352,000 rows in the proportions 4 : 3 : 3 with four negatives each, and `mixed-filtered.parquet`, the same after negatives the teacher rates as answers were removed |
| `paired` | `mixed-same-rows-filtered.parquet`, 330,078 rows: the rows of `mixed.parquet` with those negatives replaced in place, the file the published models were trained on |

On an RTX 4090, `mine` took 5 minutes for mqa and 11 for jfwir, and `score` 39 minutes for ft7, 15 for mqa and 46 for jfwir; `sets`, `pairs`, `assemble` and `paired` run on a CPU.

The SAE head was trained with the latents that fire in more than half of the training documents masked, and the vocabulary head on ruri-v3-pt-310m with the language-model head of modernbert-ja-310m grafted on. Both come from muscari's own commands:

```bash
muscari inspect-sae \
  --sae "$ROOT/models/tkhshtsh0917/ruri-v3-pt-310m-sae-65k" \
  --model "$ROOT/models/cl-nagoya/ruri-v3-pt-310m" \
  --data-files "$WORK/train/mixed.parquet" \
  --columns "pos:document=検索文書: " \
  --holdout-part all \
  --eval-tokens 2097152 \
  --seed 42 \
  --out "$WORK/masks/pt.jsonl"
muscari graft-head \
  --backbone "$ROOT/models/cl-nagoya/ruri-v3-pt-310m" \
  --head-from "$ROOT/models/sbintuitions/modernbert-ja-310m" \
  --out-dir "$WORK/grafted"
```

The masked latents are those of `pt.jsonl` whose `text_frequency` is above 0.5.

## Training and choosing

[`pilot-sae.args`](pilot-sae.args) and [`pilot-vocab.args`](pilot-vocab.args) hold the settings of the pilot runs of the two heads under today's option names: 2,000 steps of 16 queries on `mixed.parquet`, seeds 42, 43 and 44. The final runs differed only in `--max-steps 11000 --batch-size 32` and in their data, `mixed-same-rows-filtered.parquet`. A run and the score it was chosen by:

```bash
python examples/train_retriever @examples/muscari_ja_data/pilot-sae.args \
  --model "$ROOT/models/cl-nagoya/ruri-v3-pt-310m" \
  --sae "$ROOT/models/tkhshtsh0917/ruri-v3-pt-310m-sae-65k" \
  --data-files "$WORK/train/mixed.parquet" \
  --seed 43 \
  --eval-retrieval "$WORK/sets/dev-tiny" \
  --eval-caps full 64/256 \
  --divergence-guard stop \
  --out-dir "$WORK/runs/sae-43"
muscari eval-retriever \
  --model "$WORK/runs/sae-43/model" \
  --retrieval "$WORK/sets/dev-ft7" "$WORK/sets/dev-jagov" \
  --max-seq-length 512 \
  --caps full 64/256 \
  --batch-size 128 \
  --seed 42 \
  --out "$WORK/runs/sae-43/dev.json"
```

The score S of the measurement page is the mean of the nDCG@10 of dev-ft7 and dev-jagov without a cap. The vocabulary head takes `--model "$WORK/grafted"`, no `--sae`, and was scored with `--batch-size 16`. The pilot runs predate the divergence guard, and one of the SAE head's three diverged; `--divergence-guard stop` ends such a run where it is detected.

## What is known not to come out the same

- The step `mine` draws the negatives of all queries with one generator, from ranks computed in bfloat16 on a GPU. Another GPU or library version can move a document across rank 30 or 100, and every draw after that query then changes. The negatives are not expected to match those of 2026-12-05 row for row.
- The teacher's scores are computed in bfloat16 and can differ in the last digits on other hardware; a negative near the filter's thresholds (the positive's score, and 0) can then be kept or removed the other way.
- The runs were made with muscari before 0.1.3. Since 0.1.3 the heads keep the first word of a text when the ruri-v3 tokenizer merges it with the prompt's last token, which happens to texts beginning with a Latin word; such a word used to be dropped. In `mixed-filtered.parquet` 9.3% of the questions and 7.6% of the documents begin with a Latin letter, an upper bound on the texts this changes.
- The files of 2026-12-05 are not published with this folder. The steps above are the code that made them.

## A rebuild with today's code

On 2026-12-14 every step was run again on one RTX 4090 with the versions of `uv.lock` (torch 2.15.0, transformers 5.24.0, sentence-transformers 6.3.0), and each head was trained with seeds 42, 43 and 44. The new files were compared with copies kept outside this repository: of 2026-12-05, the evaluation sets' keys, the leak counts, `ft7.parquet`, the scored mqa pairs and the filtered training file; the mining pools of 2026-12-05 were not kept, and those of a rebuild of 2026-12-11 with the same steps, whose row counts match the logs of 2026-12-05, stood in for them. The bounds were fixed before the runs: the mean S within 0.010 of that of 2026-12-05 and the mean of the documents' non-zero dimensions on dev-ft7 within 15%.

- The keys kept out of training, the leak counts, the mining pools and the training rows of ft7 came out the same as those copies, the ft7 rows in the same order; the evaluation sets had the numbers of questions and documents the logs of 2026-12-05 give; the mqa pairs were those of the scored copy, row for row, and the jfwir pairs held every jfwir pair of the filtered training file. The 27 latents masked in the SAE head were found again.
- With the new scores the filter decided the same for 99.97% of the ft7 negatives, and the rows per source after the filter moved by 30 at most. The mined mqa negatives were other draws (10% of them shared), as the first point above predicts.
- None of the six runs raised an alarm of the divergence guard or broke; one of the SAE head's runs of 2026-12-05 had broken.

| Head | Mean S, 2026-12-14 | Mean S, 2026-12-05 | Non-zeros, 2026-12-14 | Non-zeros, 2026-12-05 |
| --- | --- | --- | --- | --- |
| SAE | 0.7722 | 0.7740 | 354 | 343 |
| Vocabulary | 0.7660 | 0.7662 | 583 | 574 |

The SAE head's means of 2026-12-05 are over its two runs that did not diverge.

## Licenses

The datasets and models are those of their authors, under their own licenses; read each card before using them. The code in this folder is under muscari's license.
