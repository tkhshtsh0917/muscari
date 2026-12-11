# Variants after the muscari-ja models

After the [muscari-ja models](muscari-ja.md), 25 short runs on the same encoder asked whether four inexpensive changes would close the gap to the dense ruri-v3-310m on JaGovFaqs or make queries cheaper to encode. None of them met the rule written for it before the runs were read. This page gives the runs, the rules and the results, and where on the two selection sets the sparse models lose to the dense one.

## The runs

Common to all 25: ruri-v3-pt-310m, 2,000 steps of 16 queries, each with its positive and four negatives, at most 512 tokens, learning rate 2e-5, the contrastive loss alone with the scores multiplied by 0.2, float32, the training rows of the muscari-ja models (false negatives dropped by the reranker). The SAE head is the published SAE of the encoder, frozen unless stated, with its 27 most frequent latents masked and a FLOPS weight of 3e-3. The vocabulary head is the language-model head of modernbert-ja-310m grafted onto the encoder (`muscari graft-head`), with `--shift auto`, 16 logits per position and a FLOPS weight of 3.33e-5.

| Variant | Head | What changes | Seeds |
| --- | --- | --- | --- |
| Reference | SAE, vocabulary | nothing | 42 to 45 (SAE), 42 to 44 (vocabulary) |
| FAQ rows put back | SAE | the false-negative filter had dropped 19,862 of the 110,000 mqa-ja rows; the mqa-ja places of the mixture are drawn again from all of them, so that 16,277 of its 90,138 mqa-ja rows are rows the filter had dropped (the other sources, and the number of rows, stay the same) | 42 to 45 |
| A scale per latent | SAE | `--sae-latent-gate` | 42 to 45 |
| The SAE trained | SAE | `--trainable-sae` | 42 to 45 |
| A smaller query encoder | vocabulary | `--query-model` sbintuitions/modernbert-ja-130m or sbintuitions/modernbert-ja-30m; documents keep ruri-v3-pt-310m | 42 to 44 each |

Every model was evaluated on the two selection sets of the muscari-ja models, dev-ft7 (1,373 questions, 50,000 passages) and dev-jagov (2,000 questions of JaGovFaqs-22k that are not test questions, 22,794 answers), at 512 tokens, with and without vectors cut to 64 / 256 weights. S is the mean of the two nDCG@10 values. No test set was used.

## The rules and the results

Each variant is compared with the reference of the same head and seed. The interval resamples the seeds and, within each set, the queries (10,000 times, 95%). A seed in which either run broke partway through (see [Runs that diverged](divergence.md)) was left out of that comparison: the SAE reference with seed 42, the FAQ rows with seed 45 and the trained SAE with seed 43 broke.

| Variant | Rule, written before the runs were read | Seeds compared | Result without a cap | With 64 / 256 weights | Met |
| --- | --- | --- | --- | --- | --- |
| FAQ rows put back | dev-jagov higher by at least 0.02, interval above 0 | 43, 44 | dev-jagov −0.006 (−0.013 to +0.003) | −0.002 | no |
| A scale per latent | S higher by at least 0.01, interval above 0 | 43, 44, 45 | S −0.001 (−0.008 to +0.005) | −0.001 | no |
| The SAE trained | S higher by at least 0.01, interval above 0 | 44, 45 | S −0.004 (−0.010 to +0.002) | −0.002 | no |
| Query encoder 130M | S lower by at most 0.03, and a query encoded in a third of the time or less | 42, 43, 44 | S −0.035 (−0.046 to −0.023) | −0.029 | no |
| Query encoder 30M | as above | 42, 43, 44 | S −0.048 (−0.057 to −0.040) | −0.043 | no |

- With two seeds, the interval over seeds alone is far too wide to decide anything; the rules failed on the means, which are on the wrong side of zero or short of the margin.
- The rule for the smaller query encoders did not say which value to read. Read on S without a cap, the 130M encoder falls short by 0.005; read on dev-jagov alone (−0.028) or on S with capped vectors (−0.029), it is just inside. The time to encode a query was not measured in these runs; on four CPU threads the 30M encoder took a fifth of the time of the 310M one in [an earlier measurement](query-encoder.md).
- The references themselves: S from 0.771 to 0.778 for the SAE head (seeds 43 to 45) and from 0.765 to 0.773 for the vocabulary head. With capped vectors the SAE head kept its values and the vocabulary head lost 0.02 to 0.03 on dev-ft7, as in the earlier measurements.

## Where the sparse models lose

The dense [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m), with the same prompts and the same evaluation code at 512 tokens, against the three SAE references (seeds 43 to 45). The questions are split by whether BM25 (Lucene's Japanese analysis through Pyserini, k1 0.9, b 0.4) finds a relevant document in its first 10: it misses on 491 questions of dev-jagov and 146 of dev-ft7.

| Set | ruri-v3-310m | SAE references | Difference | Where BM25 misses | Elsewhere | Share of the difference from the missed questions |
| --- | ---: | ---: | --- | --- | --- | ---: |
| dev-jagov | 0.804 | 0.767 | +0.037 (+0.028 to +0.045) | 0.486 against 0.388 | 0.907 against 0.891 | 66% |
| dev-ft7 | 0.800 | 0.781 | +0.019 | +0.124 | +0.007 | 68% |

The interval resamples the questions. dev-ft7 was held out from Wikipedia question-answering subsets that the training data of ruri-v3-310m may also hold, which was not checked; it is shown for the shape of the difference, not its size.

The gap to the dense model on dev-jagov is the gap seen on the test questions of JaGovFaqs (0.04, [Test sets](muscari-ja.md#test-sets)), and two thirds of it lies in the quarter of the questions where BM25 finds nothing. Both heads score about 0.4 there and about 0.9 elsewhere. The variants above did not help on those questions either: the per-latent scale and the trained SAE were 0.01 to 0.03 lower on them, and the smaller query encoders lost two to three times as much there as elsewhere (−0.06 to −0.11 against −0.02 to −0.04).

## What this does not show

All runs are 2,000 steps; the muscari-ja models were trained for 11,000. A change that does not help in a short run may help in a long one, and the reverse. Each variant was run with one setting, its default. The split by BM25's misses was planned before the runs were read, but the differences within the two groups have no interval.
