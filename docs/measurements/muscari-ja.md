# The muscari-ja models

How [tkhshtsh0917/muscari-ja-310m-sae](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-sae) and [tkhshtsh0917/muscari-ja-310m-vocab](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-vocab) were made: 18 pilot runs that chose the encoder, the loss and the training data, then one final run per head. The two models are reference models of the toolkit, trained the same way so that the SAE head and the vocabulary head can be compared at the scale of a usable retriever. Their cards give the usage, the data and its licenses; this page gives the runs, how the choices were made and how the training data was checked against the evaluation sets.

## The rules, fixed before the results were read

The comparisons and what would decide them were written down before any of the 18 pilot runs was read. Every choice was made on two selection sets that are no test set:

- dev-ft7: 1,373 questions held out from the Wikipedia question-answering subsets of the training data, searched in a corpus of 50,000 passages. 406 of the questions have relevant passages in the corpus that carry no judgement; the rules use all questions, and the value without those 406 is shown beside.
- dev-jagov: 2,000 questions of JaGovFaqs-22k that are not among its test questions, searched in the same 22,794 answers as the test.

The selection value S is the mean of the two nDCG@10 values, without a cap on the vectors, at 512 tokens.

| Choice | Rule |
| --- | --- |
| Encoder | ruri-v3-pt-310m over modernbert-ja-310m if its S, averaged over both heads, is higher by more than 0.01 and it is not lower on dev-ft7 |
| Distillation | the KL divergence to a reranker's scores is added to the contrastive loss only if the 95% interval of S(KL) − S(contrastive), over three seeds, lies above 0 |
| False negatives | the filtered rows are used if they raise S by more than 0.01 over the same rows unfiltered, and beat the first run with the unfiltered mixture |
| Checkpoint | of steps 4,400, 8,800 and 11,000, the one with the highest S; a later one if it is within 0.003 of the highest |
| Stopping a final run | a NaN loss, fewer than 20 non-zero weights per document, or an S at step 2,000 (checked at 2,200, the nearest saved step) lower by 0.03 or more than the pilot runs with the same settings |

The interval of the distillation rule resamples the seeds and, within each set, the queries. With three seeds it is not exact, so the t interval over the per-seed differences is shown beside it.

Two rules changed while the first four runs were under way. Before any of them had finished, the encoder rule gained its condition on dev-ft7, and the rule for false negatives a second condition: that the filtered run also beat each of the three seeds trained without the filter. Half an hour later that rule was replaced by the one in the table, together with the comparison it belongs to: the same rows with and without the filter, instead of two files that also differ in which rows they hold. By then the two SAE runs of the first stage had finished; their results were first read about an hour after the change. Under the replaced wording the filter would not have been used: the filtered run's 0.7678 is below the 0.7768 of seed 44 without the filter. A short trial of the pipeline, not one of the 18 (S 0.7075), had been read before these changes.

## Pilot runs

Common to all 18: 2,000 steps of 16 queries, each with its positive and four negatives, at most 256 tokens, learning rate 2e-5 with a linear decay after 5% warm-up, gradients clipped at 1, float32. The contrastive scores are multiplied by 0.2; with distillation, the reranker cl-nagoya/ruri-v3-reranker-310m is the teacher at temperature 4, with weight 1. FLOPS regularisation rises quadratically to its full weight over the first 30% of the steps: 3e-3 for the SAE head, 3.33e-5 for the vocabulary head.

- SAE head: the published 65,536-latent SAE of the encoder, frozen, with the latents active in more than half of the training documents left out (27 for ruri-v3-pt-310m, 65 for modernbert-ja-310m).
- Vocabulary head: the logits shifted by a value set from the data, 16 kept per position. ruri-v3-pt-310m has no language-model head; that of modernbert-ja-310m, which shares its tokenizer, was put on it.
- Data: "mixture" is 4 parts Wikipedia question answering, 3 parts web FAQ and 3 parts web pages with synthetic queries; "same rows" is the mixture without the rows the filter drops, and "same rows, filtered" the same rows with false negatives replaced; "Wikipedia" is the Wikipedia part alone, as a reference.

S, with dev-ft7 / dev-jagov; non-zero weights and FLOPS on dev-ft7, without a cap.

| Encoder | Head | Loss | Data | Seed | S | dev-ft7 / dev-jagov | Non-zero, query / document | FLOPS |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: |
| ruri-v3-pt-310m | SAE | KL | mixture | 42 | 0.7669 | 0.7927 / 0.7412 | 65 / 349 | 5.20 |
| ruri-v3-pt-310m | vocabulary | KL | mixture | 42 | 0.7537 | 0.7814 / 0.7260 | 48 / 387 | 13.23 |
| modernbert-ja-310m | SAE | KL | mixture | 42 | 0.7587 | 0.7858 / 0.7316 | 75 / 396 | 6.97 |
| modernbert-ja-310m | vocabulary | KL | mixture | 42 | 0.7330 | 0.7628 / 0.7031 | 43 / 284 | 11.07 |
| ruri-v3-pt-310m | SAE | KL | mixture | 43 | 0.7637 | 0.7935 / 0.7340 | 65 / 342 | 5.18 |
| ruri-v3-pt-310m | SAE | KL | mixture | 44 | 0.7768 | 0.7945 / 0.7592 | 66 / 341 | 5.52 |
| ruri-v3-pt-310m | SAE | contrastive | mixture | 42 | 0.1454 | 0.1390 / 0.1518 | 29 / 48 | 17.13 |
| ruri-v3-pt-310m | SAE | contrastive | mixture | 43 | 0.7731 | 0.7832 / 0.7631 | 83 / 354 | 2.91 |
| ruri-v3-pt-310m | SAE | contrastive | mixture | 44 | 0.7749 | 0.7790 / 0.7708 | 82 / 332 | 3.37 |
| ruri-v3-pt-310m | vocabulary | KL | mixture | 43 | 0.7368 | 0.7746 / 0.6991 | 46 / 345 | 11.62 |
| ruri-v3-pt-310m | vocabulary | KL | mixture | 44 | 0.7562 | 0.7845 / 0.7278 | 48 / 316 | 14.17 |
| ruri-v3-pt-310m | vocabulary | contrastive | mixture | 42 | 0.7662 | 0.7812 / 0.7512 | 97 / 597 | 14.96 |
| ruri-v3-pt-310m | vocabulary | contrastive | mixture | 43 | 0.7644 | 0.7790 / 0.7498 | 92 / 578 | 12.50 |
| ruri-v3-pt-310m | vocabulary | contrastive | mixture | 44 | 0.7679 | 0.7749 / 0.7608 | 100 / 548 | 12.88 |
| ruri-v3-pt-310m | SAE | KL | same rows | 42 | 0.7157 | 0.7322 / 0.6992 | 69 / 253 | 5.22 |
| ruri-v3-pt-310m | SAE | KL | same rows, filtered | 42 | 0.7678 | 0.7931 / 0.7425 | 65 / 335 | 5.43 |
| ruri-v3-pt-310m | SAE | KL | Wikipedia | 42 | 0.7674 | 0.7954 / 0.7394 | 66 / 341 | 4.14 |
| ruri-v3-pt-310m | vocabulary | KL | Wikipedia | 42 | 0.7479 | 0.7893 / 0.7065 | 48 / 363 | 12.29 |

With vectors capped at 64 weights per query and 256 per document, only the three vocabulary runs with the contrastive loss were clearly lower than without a cap (dev-ft7 0.7587, 0.7586, 0.7652; dev-jagov 0.7368, 0.7442, 0.7533). Their documents had 548 to 597 non-zero weights, 1.5 to 1.7 times as many as with KL (their queries about twice as many), so the cap removes more. In every other run the cap moved each set by less than 0.01.

### What the rules gave

| Choice | Difference | Without the 406 questions | Outcome |
| --- | --- | --- | --- |
| Encoder: ruri-v3-pt-310m − modernbert-ja-310m | S +0.0145 (dev-ft7 +0.0128, dev-jagov +0.0163) | S +0.0138 (dev-ft7 +0.0114) | ruri-v3-pt-310m |
| Distillation, vocabulary head: KL − contrastive | −0.0173, interval −0.0278 to −0.0074; t interval −0.0394 to +0.0049; per seed −0.0125, −0.0275, −0.0117 | −0.0177 (−0.0267 to −0.0090) | contrastive alone |
| Distillation, SAE head: KL − contrastive | +0.2047, interval −0.0096 to +0.6189; per seed +0.6215, −0.0094, +0.0019 | +0.2175 (−0.0087 to +0.6550) | contrastive alone |
| False negatives: filtered − same rows | +0.0521; +0.0009 over the first SAE run on the mixture | +0.0550; +0.0017 | filtered rows |

- Encoder. Without the 406 questions, the SAE head alone is higher on dev-ft7 with modernbert-ja-310m (0.8533 against 0.8506); the rule reads the mean of both heads, so the outcome does not change. The SAE of ruri-v3-pt-310m was trained on texts that include the passages of dev-ft7, the SAE of modernbert-ja-310m was not, which may favour ruri-v3-pt-310m on that set. The encoder was compared with the KL term on, one seed per head.
- Distillation, vocabulary head. The difference comes from dev-jagov (−0.036); on dev-ft7 it is +0.002. With all questions, as the rule reads them, the t interval over the three seeds spans 0; without the 406 questions it is −0.034 to −0.002. Either way the rule asked for KL to be shown better, which it was not. Whether the difference reflects what the teacher does well and badly was not examined.
- Distillation, SAE head. The positive mean is the diverged run below. Without it, nothing shows that the KL term helps; the rule's interval spans 0, so the contrastive loss alone is used for both heads.
- False negatives. Most of the +0.052 comes from the unfiltered run being low (0.7157; its gradient norm was 20 or more at 7 of its 20 logged steps, up to 57; the other SAE runs that did not diverge had at most one such step, one of them a single step at 170). The filtered run is level with the first run on the mixture, so the effect of the filter itself is small; the rule's two conditions are met. The comparison was made with the SAE head and the KL term, one seed; the published models use the contrastive loss alone, and the vocabulary head was not compared.
- Wikipedia alone, a reference: level with the mixture for the SAE head (0.7674 against 0.7669) and lower for the vocabulary head (0.7479 against 0.7537), lower on dev-jagov in both.

### The run that diverged

The SAE head with the contrastive loss and seed 42 trained normally to step 500 (contrastive loss 0.44 at step 100, 0.31 at step 500) and then broke down: 0.51 at step 600 with a gradient norm of 107, 1.65 at step 1,000, 3.50 at step 1,100, and between 2.8 and 4.0 afterwards, near the 4.4 of a model that cannot tell its 80 candidates apart. Its final vectors had 29 weights per query and 48 per document, with FLOPS 17: the weights gathered in a few shared latents.

The break came between steps 500 and 600, as the FLOPS weight approached its full value (reached at step 600). The two other seeds of the same setting, the seven SAE runs with KL and the eight vocabulary runs did not diverge. The cause was not examined. The final SAE run uses this setting, so it was trained with a guard that stops it when the logged contrastive loss exceeds 1.0. Later runs of the same head that broke, and the guard the retrieval example now has, are under [Runs that diverged](divergence.md).

## Final runs

One run per head on the filtered rows (330,078 rows, read once and then from the start again up to 11,000 steps of 32 queries), ruri-v3-pt-310m, the contrastive loss alone, seed 42; the other settings as in the pilot runs. Checkpoints at steps 2,200, 4,400, 8,800 and 11,000.

The first attempt was interrupted when the storage both runs wrote to filled up: the SAE run at step 3,300, while it saved that checkpoint, and the vocabulary run at step 1,045. Neither had shown a sign of divergence (the SAE run's contrastive loss went from 0.26 at step 550 to 0.17 at step 3,300, past the point where the FLOPS weight reached full value). The SAE run was continued from its checkpoint of step 2,200, with the trainer's state restored and the batches it had seen skipped; the vocabulary run was started again from the beginning. A continued run is not bit for bit the run without the interruption.

| Head | S at 2,200 | 4,400 | 8,800 | 11,000 | Published |
| --- | --- | --- | --- | --- | --- |
| SAE | 0.7591 | 0.7622 | 0.7716 | 0.7574 | 8,800 |
| vocabulary | 0.7461 | 0.7406 | 0.7652 | 0.7764 | 11,000 |

- SAE at step 2,200: dev-ft7 0.7830, dev-jagov 0.7351; 101 / 480 non-zero weights, FLOPS 5.87; not lower than the pilot runs of the same setting (seeds 43 and 44, 0.7731 and 0.7749; seed 42 diverged) by 0.03, so the run went on. The check is not like for like: the final run uses batches of 32 and its FLOPS weight was still rising at step 2,200, while the pilot runs used batches of 16 and had finished.
- SAE, each checkpoint, dev-ft7 / dev-jagov without a cap and at 64 / 256: step 2,200 0.7830 / 0.7351 and 0.7855 / 0.7298; step 4,400 0.7805 / 0.7440 and 0.7958 / 0.7415; step 8,800 0.7883 / 0.7549 and 0.7993 / 0.7467; step 11,000 0.7754 / 0.7395 and 0.7941 / 0.7319. Without the 406 questions, S is 0.7951, 0.8029 and 0.7894 at steps 4,400, 8,800 and 11,000. The rule picks step 8,800: step 11,000 is lower by 0.014.
- The SAE run did not diverge. Its contrastive loss, logged every 550 steps, went from 0.26 at step 550 to 0.17 at step 3,300, where the FLOPS weight reached its full value, and on down to 0.13 at step 9,900. After the rows began their second pass at step 10,315 it fell to 0.104 and 0.054. A fall of the training loss on rows seen before is expected whether or not the model changes, and the 1,515 steps from 8,800 to the start of the second pass come before it; no checkpoint in between was kept, so what lowered S at step 11,000 is not known. The learning rate had decayed to 21% of its peak at step 8,800 and to about 7% at step 10,315.
- Vocabulary, each checkpoint, dev-ft7 / dev-jagov without a cap and at 64 / 256: step 2,200 0.7625 / 0.7296 and 0.7445 / 0.7113; step 4,400 0.7544 / 0.7269 and 0.7366 / 0.7067; step 8,800 0.7845 / 0.7460 and 0.7589 / 0.7168; step 11,000 0.7979 / 0.7549 and 0.7716 / 0.7342. Without the 406 questions, S is 0.7740, 0.7979 and 0.8081 at steps 4,400, 8,800 and 11,000. The rule picks step 11,000, the highest by 0.011; it is also the highest with the cap and without the 406 questions.
- The vocabulary run did not diverge either. Its contrastive loss went from 0.35 at step 550 to 0.19 at step 3,300 and 0.13 at step 9,900, and fell to 0.104 and 0.050 in the second pass, as in the SAE run, while S still rose. Why the two runs differ there is not known.
- Non-zero weights per query / document and FLOPS on dev-ft7 without a cap: the SAE head at step 8,800 has 91 / 373 and 2.59, the vocabulary head at step 11,000 has 109 / 736 and 10.43. With the vocabulary head the cap costs something at every checkpoint (at step 11,000, 0.026 on dev-ft7 and 0.021 on dev-jagov); with the SAE head it raises dev-ft7 at every checkpoint, by 0.002 at step 2,200 and by 0.011 to 0.019 from step 4,400 on. Both models are level on dev-jagov (0.7549); the vocabulary head is 0.005 higher in S without a cap and the SAE head 0.020 higher with it.
- S at step 8,800 is level with the two pilot runs of the same setting (0.7731 and 0.7749, after 2,000 steps of 16 queries on the unfiltered mixture), though by step 8,800 the final run had seen 281,600 rows against 32,000. The settings differ (batch size, the filtered rows, the length of the run), so the comparison says only that the longer run did not raise S on the selection sets.
- The vocabulary run at step 11,000 is 0.009 to 0.012 above the three pilot runs of its setting (0.7662, 0.7644 and 0.7679): +0.017 to +0.023 on dev-ft7 and −0.006 to +0.005 on dev-jagov. Its document vectors are longer, 736 non-zero weights against 548 to 597, and with the cap its S, 0.7529, lies within that of the pilot runs (0.7477 to 0.7592). The same settings differ as for the SAE head. With the cap, neither head gained from the longer run.

## The training data and the evaluation sets

The cards list the sources of the fine-tuning rows, their licenses and how the negatives were made. What follows is what was checked beyond that.

**Overlap with the evaluation sets.** A candidate row was left out before the fine-tuning rows were drawn when its question is a question of an evaluation set or of a selection set, or when its positive contains two 60-character pieces of a relevant document of such a set, taken at one third and at one half of that document. Candidates left out (counted among the candidates, not among the 352,000 rows drawn), by the first reason that matched:

| Source | JQaRA | JaGovFaqs | MIRACL | JaCWIR | Selection sets | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia question answering | 20 questions, 1,687 positives | 0 | 1,144 positives | 7 positives | 7,668 questions, 2,070 positives | 12,596 |
| mqa-ja | 0 | 2 positives | 0 | 1 question | 0 | 3 |
| JFWIR | 7 positives | 7 positives | 2 positives | 1 question, 3 positives | 1 question | 21 |

- The questions of the Wikipedia selection set were taken from the same subsets, so most of its 9,738 rows are those questions and their other rows. No row matched the NLP Journal sets.
- Negatives and the pools they were mined from were not checked, and a document shorter than 60 characters is found only as a whole.
- The frozen SAE of the SAE model was trained, without labels, on the texts of the seven Wikipedia subsets with 5% of the rows held out and only the questions of JQaRA left out. It has seen the passages this check kept out of the fine-tuning rows (1,687 positives of JQaRA test, 1,144 of MIRACL, 7 of JaCWIR) and those of the Wikipedia selection set.
- The teacher read 512 tokens of a text and the models 256.

**Data derived from MS MARCO.** None of it is in the fine-tuning rows: the `hard_negatives` configuration of JFWIR was left out because its negatives were narrowed down with a reranker whose card lists such data among its training data. One step upstream, read from the cards on 2026-12-06:

- The teacher, cl-nagoya/ruri-v3-reranker-310m, was trained on [cl-nagoya/ruri-v3-dataset-reranker](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-reranker), whose card lists Mr. TyDi, MIRACL, Auto Wiki QA Nemotron, JSQuAD, JQaRA (dev and unused), JaQuAD, MKQA, Quiz Works and Quiz No Mori. Its positives and negatives were filtered by the mean score of five rerankers ([hpprc/reranker-scores](https://huggingface.co/datasets/hpprc/reranker-scores)): BAAI/bge-reranker-v2-m3, Alibaba-NLP/gte-multilingual-reranker-base, cl-nagoya/ruri-reranker-large, cl-nagoya/ruri-v3-reranker-310m-preview and hotchpotch/japanese-reranker-cross-encoder-large-v1. What those five were trained on was not examined.
- The model that mined the negatives, cl-nagoya/ruri-v3-310m, was fine-tuned on [cl-nagoya/ruri-v3-dataset-ft](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-ft), whose card lists the same sources and three natural-language-inference sets.
- The [Ruri paper](https://arxiv.org/abs/2409.07737), on the first models of the series, says mMARCO was left out of the retrieval training over the license of MS MARCO and the quality of the translation.
- The pre-training data of the encoder, cl-nagoya/ruri-v3-pt-310m, is named on its card (cl-nagoya/ruri-v3-dataset-pt) but could not be read; what it holds was not examined.

**The evaluation sets, as loaded.** [hotchpotch/JQaRA](https://huggingface.co/datasets/hotchpotch/JQaRA) (test), mteb/JaGovFaqsRetrieval, mteb/NLPJournalTitleAbsRetrieval.V2, mteb/NLPJournalTitleIntroRetrieval.V2, mteb/NLPJournalAbsIntroRetrieval.V2, mteb/MIRACLJaRetrievalLite and mteb/JaCWIRRetrievalLite, scored with this toolkit's evaluation code and not with the MTEB library. JaCWIR is used for evaluation only.

## Test sets

nDCG@10 at 512 tokens, the sets as listed above; the baselines measured with the same code. One training run per model, so every interval below covers the choice of questions only.

| nDCG@10 | JQaRA | JaGovFaqs | NLP Journal title-abs / title-intro / abs-intro | MIRACL (Lite) | JaCWIR (Lite) |
| --- | --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | 0.710 | 0.730 | 0.978 / 0.892 / 0.961 | 0.692 | 0.910 |
| the same, 64 / 256 weights | 0.708 | 0.729 | 0.980 / 0.888 / 0.956 | 0.691 | 0.909 |
| muscari-ja-310m-vocab | 0.713 | 0.733 | 0.980 / 0.898 / 0.963 | 0.711 | 0.918 |
| the same, 64 / 256 weights | 0.682 | 0.714 | 0.979 / 0.876 / 0.954 | 0.658 | 0.907 |
| cl-nagoya/ruri-v3-310m (dense) | 0.706 | 0.774 | 0.979 / 0.873 / 0.947 | 0.705 | 0.841 |
| hotchpotch/japanese-splade-v2 | 0.622 | 0.725 | 0.980 / 0.804 / 0.901 | 0.744 | 0.908 |
| BM25 (Lucene, Japanese analyzer, k1 0.9, b 0.4) | 0.527 | 0.585 | 0.971 / 0.953 / 0.986 | 0.430 | 0.902 |

| recall@100 | JaGovFaqs | NLP Journal title-abs / title-intro / abs-intro | MIRACL (Lite) | JaCWIR (Lite) |
| --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | 0.948 | 0.994 / 0.994 / 0.992 | 0.992 | 0.992 |
| the same, 64 / 256 weights | 0.947 | 0.994 / 0.994 / 0.992 | 0.989 | 0.992 |
| muscari-ja-310m-vocab | 0.949 | 1.000 / 0.994 / 0.994 | 0.993 | 0.991 |
| the same, 64 / 256 weights | 0.944 | 0.998 / 0.990 / 0.994 | 0.986 | 0.990 |
| cl-nagoya/ruri-v3-310m (dense) | 0.962 | 0.998 / 0.992 / 0.996 | 0.986 | 0.972 |
| hotchpotch/japanese-splade-v2 | 0.936 | 0.994 / 0.971 / 0.988 | 0.995 | 0.991 |
| BM25 | 0.874 | 0.994 / 0.998 / 0.996 | 0.943 | 0.987 |

Differences of nDCG@10, with 95% bootstrap intervals over the questions (10,000 resamples):

| | JQaRA | JaGovFaqs | NLP title-abs | NLP title-intro | NLP abs-intro | MIRACL (Lite) | JaCWIR (Lite) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAE − vocabulary | −0.003 (−0.009 to +0.003) | −0.003 (−0.012 to +0.006) | −0.002 (−0.009 to +0.005) | −0.006 (−0.019 to +0.007) | −0.002 (−0.011 to +0.006) | −0.020 (−0.034 to −0.005) | −0.008 (−0.013 to −0.003) |
| the same, both at 64 / 256 | +0.025 (+0.018 to +0.033) | +0.015 (+0.005 to +0.025) | +0.001 (−0.005 to +0.008) | +0.012 (−0.003 to +0.028) | +0.002 (−0.008 to +0.013) | +0.034 (+0.017 to +0.050) | +0.003 (−0.002 to +0.008) |
| SAE − ruri-v3-310m | +0.004 (−0.003 to +0.012) | −0.043 (−0.054 to −0.033) | −0.001 (−0.011 to +0.010) | +0.019 (+0.000 to +0.039) | +0.014 (+0.002 to +0.027) | −0.014 (−0.029 to +0.002) | +0.069 (+0.062 to +0.077) |
| vocabulary − ruri-v3-310m | +0.007 (−0.001 to +0.015) | −0.040 (−0.051 to −0.029) | +0.001 (−0.008 to +0.011) | +0.025 (+0.007 to +0.044) | +0.016 (+0.004 to +0.029) | +0.006 (−0.011 to +0.023) | +0.077 (+0.070 to +0.085) |
| SAE − japanese-splade-v2 | +0.088 (+0.079 to +0.097) | +0.005 (−0.005 to +0.016) | −0.002 (−0.010 to +0.006) | +0.088 (+0.066 to +0.111) | +0.060 (+0.043 to +0.077) | −0.053 (−0.070 to −0.036) | +0.003 (−0.003 to +0.009) |
| vocabulary − japanese-splade-v2 | +0.091 (+0.082 to +0.100) | +0.008 (−0.002 to +0.019) | +0.000 (−0.008 to +0.009) | +0.094 (+0.071 to +0.118) | +0.062 (+0.045 to +0.080) | −0.033 (−0.050 to −0.017) | +0.011 (+0.005 to +0.016) |

Non-zero weights per query / document without a cap, and FLOPS (at 64 / 256 the FLOPS fall to 0.9 to 3.4 for the SAE model and 2.2 to 6.8 for the vocabulary model on these four sets):

| | JQaRA | JaGovFaqs | MIRACL (Lite) | JaCWIR (Lite) |
| --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | 118 / 317, 2.83 | 113 / 193, 6.02 | 72 / 304, 1.87 | 91 / 264, 2.82 |
| muscari-ja-310m-vocab | 127 / 623, 8.68 | 153 / 376, 16.05 | 81 / 595, 8.51 | 124 / 492, 8.53 |
| hotchpotch/japanese-splade-v2 | 30 / 209, 3.44 | 41 / 191, 7.05 | 19 / 206, 3.18 | 29 / 178, 3.45 |

The NLP Journal sets at 8,192 tokens, beside the main table and not used for any choice (the models were trained at 256 tokens): muscari-ja-310m-sae 0.978 / 0.971 / 0.992 (0.980 / 0.970 / 0.992 at 64 / 256), muscari-ja-310m-vocab 0.980 / 0.973 / 0.990 (0.979 / 0.960 / 0.992), ruri-v3-310m 0.979 / 0.965 / 0.990. japanese-splade-v2 reads at most 512 tokens.

JQaRA, split by whether this project's earlier measurements had used a question (800) or not (867):

| | All 1,667 | The 800 | The 867 |
| --- | --- | --- | --- |
| muscari-ja-310m-sae | 0.710 | 0.710 | 0.710 |
| the same, 64 / 256 | 0.708 | 0.706 | 0.709 |
| muscari-ja-310m-vocab | 0.713 | 0.711 | 0.716 |
| the same, 64 / 256 | 0.682 | 0.677 | 0.687 |
| ruri-v3-310m | 0.706 | 0.702 | 0.710 |
| japanese-splade-v2 | 0.622 | 0.616 | 0.628 |
| BM25 | 0.527 | 0.524 | 0.530 |

- **Without a cap the two heads are level** on five of the seven sets; the vocabulary head is ahead on MIRACL (0.020) and JaCWIR (0.008). **At 64 / 256 the SAE head is ahead** on JQaRA (0.025), JaGovFaqs (0.015) and MIRACL (0.034), because the SAE model loses at most 0.005 to the cap on any set and the vocabulary model up to 0.054. This is the shape the selection sets showed.
- **Against the dense ruri-v3-310m**, which its authors fine-tuned with their own recipe, both models are level on JQaRA and MIRACL, ahead on JaCWIR by 0.07 to 0.08 and on two of the NLP Journal sets by 0.01 to 0.03 (for the SAE model on title to introduction the interval reaches 0), and behind on JaGovFaqs by about 0.04. JaGovFaqs is not in the fine-tuning rows. ruri-v3-310m was not measured on its selection set before the test; measured later, it scores 0.804 there, 0.049 above both models (0.755). Against three shorter SAE runs, two thirds of its lead lies on the questions BM25 misses ([Variants after the muscari-ja models](variants.md#where-the-sparse-models-lose)).
- **Against japanese-splade-v2** both models are ahead on JQaRA and two NLP Journal sets by 0.06 to 0.09 and behind on MIRACL by 0.03 to 0.05.
- **The questions looked at before do not stand out**: no model scores lower on the 867 than on the 800 by more than 0.001.
- At 8,192 tokens the two models, trained at 256, are level with ruri-v3-310m on these three sets: the six paired differences lie between −0.001 and +0.007, and every interval spans 0.
- The intervals are read one by one, without a correction for the 42 comparisons in the table; a lower bound near 0, as for the SAE model against ruri-v3-310m on title to introduction, is weak evidence.
- The published models state 512 tokens, the length of these measurements, as their default input length (`model_max_length` of the tokenizer configuration); they were saved with the training length, 256. Until the repositories were updated with the cards for 0.2.1, their `tokenizer.json` also cut a text at 256 tokens for a program that reads that file directly with the `tokenizers` library; the setting has been removed. Loading with muscari or Sentence Transformers was not affected: for both models the token ids and the vectors of a long text are the same before and after.

## JMTEB-lite

The 16 retrieval and reranking tasks of JMTEB-lite (v1), run with the MTEB library (2.27.37, `mteb.evaluate`) after the models were published, in float32 on an RTX 4090. The values are MTEB's main score, nDCG@10, on the test splits (the development split for MIRACL reranking). For the reranking tasks the sparse vectors were scored as they are, without converting them to dense arrays; on JQaRA this gave the same score as MTEB's standard path to six decimals. JaGovFaqs, the three NLP Journal sets, MIRACL (Lite) and JaCWIR (Lite) are the sets of the test table above, and the two models' values at 512 tokens agree with it to 0.001; JQaRA here is a smaller lite set. One value per model, without intervals: differences of 0.02 or less are not read below.

| Task | SAE, 512 | Vocabulary, 512 | japanese-splade-v2, 512 | SAE, 8,192 | Vocabulary, 8,192 | ruri-v3-310m, 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jaqket (lite) | 0.749 | 0.743 | 0.703 | 0.765 | 0.718 | 0.733 |
| Mr. TyDi (lite) | 0.609 | 0.623 | 0.650 | 0.611 | 0.622 | 0.622 |
| JaGovFaqs | 0.730 | 0.733 | 0.725 | 0.729 | 0.732 | 0.773 |
| NLP Journal title-abs | 0.978 | 0.980 | 0.980 | 0.978 | 0.980 | 0.979 |
| NLP Journal title-intro | 0.892 | 0.898 | 0.804 | 0.971 | 0.973 | 0.965 |
| NLP Journal abs-intro | 0.961 | 0.963 | 0.901 | 0.992 | 0.990 | 0.990 |
| NLP Journal abs-article | 0.963 | 0.966 | 0.892 | 0.996 | 0.997 | 0.996 |
| JaCWIR (lite) | 0.910 | 0.917 | 0.907 | 0.909 | 0.917 | 0.840 |
| MIRACL (lite) | 0.692 | 0.711 | 0.744 | 0.691 | 0.711 | 0.706 |
| Mintaka | 0.234 | 0.191 | 0.210 | 0.234 | 0.191 | 0.336 |
| MLDR | 0.383 | 0.351 | 0.347 | 0.562 | 0.538 | 0.440 |
| ESCI, reranking | 0.824 | 0.825 | 0.818 | 0.824 | 0.825 | 0.839 |
| JQaRA (lite), reranking | 0.715 | 0.717 | 0.628 | 0.715 | 0.717 | 0.699 |
| JaCWIR (lite), reranking | 0.931 | 0.936 | 0.930 | 0.930 | 0.935 | 0.876 |
| MIRACL, reranking | 0.669 | 0.687 | 0.696 | 0.669 | 0.687 | 0.684 |
| MLDR, reranking | 0.918 | 0.924 | 0.905 | 0.980 | 0.984 | 0.935 |
| Mean of the 16 | 0.760 | 0.760 | 0.740 | 0.785 | 0.782 | 0.776 |
| Mean of the 11 retrieval tasks | 0.737 | 0.734 | 0.715 | 0.767 | 0.761 | 0.762 |
| Mean of the 5 reranking tasks | 0.811 | 0.818 | 0.795 | 0.824 | 0.829 | 0.807 |

- Read at 8,192 tokens, as ruri-v3-310m was, both models are at or above it on average (+0.009 and +0.007 over the 16 tasks, from the unrounded scores). By more than 0.02 they are ahead on JaCWIR (0.05 to 0.08, retrieval and reranking) and MLDR (0.05 to 0.12), and the SAE model on Jaqket (0.03); they are behind on JaGovFaqs (0.04) and Mintaka (0.10 and 0.15). Every other difference, JQaRA and ESCI among them, is 0.02 or less.
- Reading 8,192 tokens instead of 512 raised the means of the retrieval tasks by 0.03 and of the reranking tasks by 0.01, almost all of it on the sets with long documents (the NLP Journal introductions and articles, MLDR); the vocabulary model lost 0.025 on Jaqket. The models were trained at 256 tokens.
- japanese-splade-v2 reads at most 512 tokens. It is the highest of the three at 512 on Mr. TyDi and MIRACL.

Mintaka, split by question (2,312 questions over 1,592 documents, each with one relevant document, at 512 tokens with this toolkit's evaluation code, within 0.005 of the values above; BM25 as in the test table scores 0.149):

| Questions | Count | ruri-v3-310m | SAE | Vocabulary |
| --- | ---: | ---: | ---: | ---: |
| All | 2,312 | 0.336 | 0.234 | 0.191 |
| BM25 finds no relevant document in its first 10 | 1,840 | 0.230 | 0.116 | 0.095 |
| The others | 472 | 0.747 | 0.696 | 0.566 |
| Shortest third of the relevant documents (1 to 7 characters) | 770 | 0.355 | 0.188 | 0.116 |
| Middle third (7 to 10 characters) | 770 | 0.303 | 0.203 | 0.164 |
| Longest third (10 to 71 characters) | 772 | 0.349 | 0.312 | 0.294 |

The thirds were cut by rank, so documents of exactly 7 or 10 characters fall on both sides of a boundary. The documents of Mintaka are the names of the answers. The shorter they are, the further the sparse models fall behind the dense one: by 0.17 and 0.24 on the shortest third, and by 0.04 and 0.06 on the longest. The gap comes from the query's side. The name of the answer is in the question for 7% of the questions, and a sparse query scores a document only through the dimensions both have.

| Questions whose relevant document is not first, by its length | Count | Share no dimension with it | No weights on the query's own dimensions put it first | Non-zero weights, query / relevant document (median) |
| --- | ---: | ---: | ---: | ---: |
| SAE, shortest third | 681 | 302 | 60% | 83 / 28 |
| SAE, middle third | 671 | 143 | 57% | 87 / 46 |
| SAE, longest third | 640 | 78 | 40% | 86 / 60 |
| Vocabulary, shortest third | 719 | 52 | 40% | 94 / 30 |
| Vocabulary, middle third | 698 | 12 | 31% | 101 / 45 |
| Vocabulary, longest third | 641 | 6 | 22% | 101 / 60 |

The queries do not run out of non-zero weights; they lack the answer's. A shorter name has fewer dimensions, so an overlap is less likely. The fourth column was computed with the relevant document known, by a linear program over non-negative weights, on vectors without a cap; the first of its two possible cases, no shared dimension, is counted in the third column and included in the fourth.

## Search time

Time per query to search an index and to encode a query, measured separately, on different machines, with the queries of MIRACL (Lite, 860 queries over 105,064 documents) and JaCWIR (Lite, 4,000 queries over 302,638 documents). The protocol was written down before any real vector was timed.

### Searching

- The document and query vectors were encoded beforehand on the GPU at 512 tokens; encoding is not in these times.
- Two engines on one processor thread of an AMD Ryzen 9 7950X, one query at a time: Lucene through Pyserini 2.5 (`SimpleImpactSearcher`, one segment, the weights stored as 8-bit integers: the largest document weight becomes 255, a weight below 0.5 becomes 1), and an exhaustive index in NumPy that reads every posting list of a query's terms to its end, which costs what FLOPS counts. Lucene skips postings that cannot reach the top, the exhaustive index does not.
- Two untimed passes over all queries, then three timed ones; per query the median of the three. Reported: mean and 95th percentile in milliseconds, at k = 10 and k = 100 (a first stage in front of a reranker).
- Limits of the two engines, as the harness records them: each Lucene call goes through pyjnius, which adds a fixed cost per query, and the exhaustive index also passes once over all documents per query. Compare times within an engine rather than across them.
- The vectors were encoded again for this measurement, in batches of another size; on JaCWIR the exhaustive ranking's figures differ from the test table by up to 0.001, on MIRACL not at all.
- The vectors as they are, and capped at 64 weights per query and 256 per document. japanese-splade-v2 is measured the same way; BM25 is Lucene with its Japanese analyzer, the analysis of the query inside the timed call.
- Lucene's ranking from integer weights is compared with the exact ranking from the float weights: its nDCG@10 and recall@100 are reported beside the times. Lucene's top 10 shares 98.6% to 99.8% of the exact top 10.

Milliseconds per query at k = 100 (mean / 95th percentile), with the time at k = 10 (mean), and the accuracy of each engine's top 100:

| Model | Set | Vectors | Non-zero, query / document | FLOPS | Postings read per query | Exhaustive: nDCG@10 / R@100 | ms@100 | ms@10 | Lucene: nDCG@10 / R@100 | ms@100 | ms@10 | Index, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | MIRACL | no cap | 72 / 304 | 1.87 | 196,090 | 0.692 / 0.992 | 1.87 / 2.68 | 1.85 | 0.691 / 0.993 | 2.38 / 3.40 | 1.51 | 75.1 |
| | | 64 / 256 | 60 / 230 | 1.22 | 128,091 | 0.691 / 0.989 | 2.14 / 11.29 | 2.12 | 0.690 / 0.989 | 1.98 / 2.32 | 1.20 | 59.9 |
| muscari-ja-310m-vocab | MIRACL | no cap | 81 / 595 | 8.51 | 894,251 | 0.711 / 0.993 | 3.61 / 5.57 | 3.60 | 0.711 / 0.993 | 4.38 / 6.59 | 2.97 | 134.1 |
| | | 64 / 256 | 61 / 248 | 3.90 | 410,119 | 0.658 / 0.986 | 2.07 / 2.91 | 2.07 | 0.658 / 0.986 | 2.85 / 3.67 | 1.84 | 63.1 |
| japanese-splade-v2 | MIRACL | no cap | 19 / 206 | 3.18 | 334,177 | 0.744 / 0.995 | 1.65 / 2.22 | 1.64 | 0.744 / 0.995 | 1.91 / 2.64 | 1.00 | 45.7 |
| | | 64 / 256 | 19 / 193 | 3.10 | 325,576 | 0.744 / 0.995 | 1.63 / 2.19 | 1.61 | 0.743 / 0.995 | 1.89 / 2.60 | 0.97 | 43.3 |
| BM25 | MIRACL | text | | | | | | | 0.430 / 0.943 | 0.78 / 0.89 | 0.18 | 12.4 |
| muscari-ja-310m-sae | JaCWIR | no cap | 91 / 264 | 2.82 | 854,916 | 0.910 / 0.991 | 4.97 / 6.97 | 4.96 | 0.910 / 0.990 | 5.35 / 7.86 | 3.84 | 178.0 |
| | | 64 / 256 | 63 / 238 | 1.61 | 486,113 | 0.909 / 0.991 | 4.47 / 5.19 | 4.45 | 0.909 / 0.991 | 3.75 / 4.81 | 2.57 | 164.0 |
| muscari-ja-310m-vocab | JaCWIR | no cap | 124 / 492 | 8.53 | 2,580,218 | 0.918 / 0.991 | 10.20 / 15.37 | 10.20 | 0.917 / 0.990 | 10.43 / 16.20 | 7.99 | 322.1 |
| | | 64 / 256 | 64 / 256 | 2.65 | 801,939 | 0.906 / 0.990 | 4.57 / 6.28 | 4.55 | 0.905 / 0.989 | 4.54 / 6.02 | 3.26 | 182.1 |
| japanese-splade-v2 | JaCWIR | no cap | 29 / 178 | 3.45 | 1,043,072 | 0.907 / 0.992 | 5.00 / 6.81 | 4.98 | 0.907 / 0.991 | 4.24 / 6.17 | 2.81 | 112.0 |
| | | 64 / 256 | 29 / 176 | 3.41 | 1,032,194 | 0.907 / 0.991 | 4.97 / 6.75 | 4.95 | 0.907 / 0.991 | 4.20 / 6.12 | 2.78 | 110.6 |
| BM25 | JaCWIR | text | | | | | | | 0.902 / 0.987 | 1.14 / 1.50 | 0.42 | 35.9 |

- **Lucene's integer weights cost no accuracy**: its nDCG@10 and recall@100 differ from the exact ranking's by at most 0.001 at three decimals.
- **Without a cap the vocabulary model takes about twice as long as the SAE model** in Lucene (4.4 against 2.4 ms on MIRACL, 10.4 against 5.4 on JaCWIR), while it reads 3.0 to 4.6 times as many postings; its index is 1.8 times as large. **With the cap the difference shrinks** to 2.8 against 2.0 and 4.5 against 3.8 ms.
- **japanese-splade-v2 is faster than both without a cap** (1.9 and 4.2 ms), though it reads more postings than the SAE model: its queries have 19 to 29 non-zero weights against 72 to 124. In the exhaustive index too it is faster than the SAE model on MIRACL with 1.7 times the postings, so the number of query terms counts besides the postings read. This is a reading of these two sets, not a model of the cost.
- **BM25 takes 0.8 to 1.1 ms**, its query analysis included.
- The three learned sparse models search 105,000 to 300,000 documents in 1.9 to 10.4 milliseconds per query (mean, k = 100) on one thread. Encoding a query took 0.1 to 0.3 seconds on the processor of another machine (below), so on any processor of this class most of the time of a query is likely its encoding; a later measurement on one machine confirmed it ([below](#two-engines-and-the-whole-query-on-one-machine)).
- The exhaustive index's 95th percentile of the SAE model at 64 / 256 on MIRACL (11.29 ms, against a mean of 2.14) means about one query in twenty was slow in at least two of the three timed passes; the cause was not examined.

### Encoding a query

The first 200 queries of MIRACL (Lite), with each model's query prompt, float32, at most 512 tokens, on a rented machine of its own (an AMD EPYC 7352 and an NVIDIA RTX 4090). One query per call, and the 200 queries in batches of 32 (the last of 8); the same passes as above, the GPU synchronised in every call. For the GPU the tool did not set PyTorch's thread count for the processor, which the part of each call done there may use: the SAE model ran with the default, the vocabulary model with the four threads left by the setting before it. Milliseconds per query: mean / 95th percentile for one query per call, and the time of all batches divided by 200 for the batches (corrected after a review: a first version divided every batch, the last one included, by 32):

| | GPU, one query | GPU, batches of 32 | CPU 1 thread, one query | CPU 1 thread, batches of 32 | CPU 4 threads, one query | CPU 4 threads, batches of 32 |
| --- | --- | --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | 17.7 / 20.6 | 1.0 | 302.4 / 354.7 | 170.2 | 118.3 / 139.5 | 63.8 |
| muscari-ja-310m-vocab | 19.1 / 20.2 | 1.2 | 340.3 / 411.2 | 216.5 | 131.7 / 156.1 | 79.1 |

- On this machine's processor, encoding a query takes 0.1 to 0.3 seconds, against 2 to 10 milliseconds for the search measured on another processor above.
- The two heads cost about the same to encode; the vocabulary head's 102,400 logits per token add about 10% to 30% on the processor.
- On the GPU most of the time of one query is fixed per call: the median batch of 32 takes about 27 milliseconds with the SAE model and 36 with the vocabulary model, against 18 and 19 for one query. The times are of `encode_query` of Sentence Transformers 6.3, called from Python, tokenisation and the conversion to a sparse tensor included. [The earlier measurement of a smaller query encoder](query-encoder.md#time-to-encode-a-query) gave about 6 milliseconds for one query of a 310M model on a GPU and 104 to 114 on four processor threads; the processor times are close to those here (76 ms per query in batches there, 64 to 79 here), the GPU times are not, and the reason was not examined. The tool of that measurement divided the time of the batches by the number of queries, so the correction above does not apply to it.

### Two engines and the whole query, on one machine

Measured after the models were published, with a protocol written down before any vector was timed: the same two sets with all their queries (860 for MIRACL, 4,000 for JaCWIR (Lite)), on one rented processor (an AMD Ryzen Threadripper 7960X, 8 virtual cores and 32 GB of memory given to the machine), one engine at a time. The figures marked † come from a second machine of the same kind.

- The vectors were encoded beforehand on a GPU at 512 tokens with Sentence Transformers 6.3 (the muscari-ja models loaded with muscari 0.2.1), as they are and capped at 64 / 256.
- [Qdrant](https://qdrant.tech/) 1.20.0 as a server, the sparse index in memory with float32 weights. One Python client sends one query at a time over gRPC, k = 100; the time is that of the whole call, the client and the round trip included, and the server's threads were not limited. 1.20.1 to 1.20.3 did not start on the machine's system libraries.
- [Seismic](https://github.com/TusKANNy/seismic), an approximate engine, through its Python package `tuskanny` 0.1.0, inside the Python process on one thread, one query at a time, k = 100. Two indexes per row (`n_postings`, Seismic's budget of postings per list, set to a quarter of the mean length of the non-empty lists and to that mean; its log reports 34% to 58% of the budget kept per list on average; the other settings at their defaults) and 25 search settings (`query_cut` and `heap_factor`). Of the 50 combinations two are reported: the fastest whose top 10 shares on average at least 95% of the exact top 10, and the fastest at 99% or more; they were chosen on one timed pass, then timed again as below. The Seismic helper of Sentence Transformers uses another package, `pyseismic-lsr`, which was not run here.
- Two untimed passes and three timed ones, the median per query, then mean and 95th percentile (in parentheses) in milliseconds. The index size is the storage folder for Qdrant, and for Seismic the size in memory that the package reports, of the index the 99% setting used.

| Model | Set | Vectors | Exact nDCG@10 | Qdrant: nDCG@10 / ms | Qdrant storage, MB | Seismic, 95% of the top 10: ms | Seismic, 99%: nDCG@10 / ms | Seismic index, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | MIRACL | no cap | 0.692 | 0.692 / 1.31 (1.42) | 676 | 0.22 (0.29) | 0.691 / 0.35 (0.46) | 948 |
|  |  | 64 / 256 | 0.691 | 0.691 / 1.17 (1.22) | 638 | 0.13 (0.16) | 0.691 / 0.19 (0.23) | 633 |
| muscari-ja-310m-vocab | MIRACL | no cap | 0.711 | 0.711 / 1.51 (1.86) | 1,033 | 0.52 (0.69) | 0.710 / 1.35 (1.84) | 2,967 |
|  |  | 64 / 256 | 0.658 | 0.658 / 1.25 (1.38) | 644 | 0.25 (0.31) | 0.658 / 0.36 (0.48) | 2,557 |
| japanese-splade-v2 | MIRACL | no cap | 0.744 | 0.744 / 1.03 (1.09) | 606 | 0.14 (0.20) | 0.742 / 0.14 (0.20) | 332 |
|  |  | 64 / 256 | 0.744 | 0.744 / 1.01 (1.07) | 566 | 0.13 (0.17) | 0.744 / 0.18 (0.25) | 313 |
| muscari-ja-310m-sae | JaCWIR | no cap | 0.910 | 0.910 / 1.79 (2.03) | 1,270 | 0.58 (0.77) | 0.911 / 1.17 (1.73) | 4,637 |
|  |  | 64 / 256 | 0.909 | 0.909 / 2.07 (2.18) | 1,161 | 0.46 (0.60) | 0.909 / 0.89 (1.29) | 4,173 |
| muscari-ja-310m-vocab | JaCWIR | no cap | 0.918 | 0.917 / 2.41 (3.32) | 1,961 | 1.18 (1.62)† | 0.918 / 3.02 (4.52)† | 15,694† |
|  |  | 64 / 256 | 0.906 | 0.905 / 2.03 (2.29) | 1,264 | 0.65 (0.91) | 0.907 / 1.48 (2.03) | 6,643 |
| japanese-splade-v2 | JaCWIR | no cap | 0.907 | 0.907 / 1.85 (2.14) | 943 | 0.37 (0.53) | 0.907 / 0.92 (1.44) | 1,546 |
|  |  | 64 / 256 | 0.907 | 0.907 / 1.81 (2.09) | 940 | 0.38 (0.54) | 0.908 / 0.78 (1.22) | 1,499 |

- **Qdrant's results are those of an exact search, nearly.** Its top 10 shares 99.3% to 100% of the exact top 10, and its nDCG@10 is within 0.002 of the exact one (slightly lower in all six JaCWIR rows; the cause was not examined). A call takes 1.0 to 2.4 ms.
- **Seismic is faster than Qdrant in eleven of the twelve rows** at the setting that keeps 99% of the exact top 10, by 1.1 to 7.3 times (0.14 to 1.5 ms against 1.0 to 2.1 ms). The two times were not measured over the same path: Qdrant's include a client and a round trip, Seismic's are one thread inside the process.
- **For the muscari-ja models, Seismic's index at the 99% setting is larger than Qdrant's storage in every row but one** (the SAE model on MIRACL with the cap, 633 against 638 MB): 0.9 against 0.7 GB for the SAE model on MIRACL and 4.6 against 1.3 GB on JaCWIR, without a cap. The 95% setting sometimes uses the smaller index of the two (1.7 instead of 4.6 GB for the SAE model on JaCWIR). japanese-splade-v2 has the smallest Seismic index on both sets (0.3 and 1.5 GB) and the fastest Seismic search on both sets.
- **The vocabulary model on JaCWIR without a cap has the largest index, and there Seismic is slower than Qdrant**: 15.7 GB at the 99% setting (5.6 GB for the other index) and 3.0 against 2.4 ms. The first run of the measuring tool was stopped while it timed this row's settings again, with both indexes in memory at once on the 32 GB machine. The figures marked † come from a second run with a tool that loads one index at a time, on another machine of the same kind, which went through the same 50 combinations 7% to 11% faster than the first. Qdrant's 2.4 ms is from the first machine, where the one-pass time of the same Seismic setting was 3.3 ms.
- **On MIRACL the cap speeds up Seismic without a loss for the SAE model** (0.35 to 0.19 ms at the same accuracy; on JaCWIR 1.17 to 0.89 ms, and 0.911 to 0.909 nDCG@10); for the vocabulary model it costs 0.054 nDCG@10 on MIRACL, as in the Lucene table above.
- These times come from another machine than the Lucene ones above; compare within this table.

The whole query: the first 200 queries of each set, encoded on the processor with each model's query prompt (PyTorch 2.8, float32, at most 512 tokens, one query per call), capped where the row says so, and searched. Milliseconds per query, mean:

| Model | Set | Vectors | Encoding, 1 thread | Encoding, 4 threads | Whole query, 4 threads: Qdrant / Seismic 95% / Seismic 99% |
| --- | --- | --- | --- | --- | --- |
| muscari-ja-310m-sae | MIRACL | no cap | 170 | 70 | 75 / 73 / 73 |
|  |  | 64 / 256 | 170 | 74 | 76 / 74 / 74 |
| muscari-ja-310m-vocab | MIRACL | no cap | 198 | 87 | 89 / 87 / 88 |
|  |  | 64 / 256 | 199 | 87 | 89 / 86 / 83 |
| japanese-splade-v2 | MIRACL | no cap | 65 | 42 | 33 / 31 / 31 |
|  |  | 64 / 256 | 65 | 31 | 44 / 31 / 31 |
| muscari-ja-310m-sae | JaCWIR | no cap | 192 | 122 | 124 / 123 / 124 |
|  |  | 64 / 256 | 192 | 84 | 88 / 85 / 86 |
| muscari-ja-310m-vocab | JaCWIR | no cap | 206† | 94† | 96 / 91 / 102† |
|  |  | 64 / 256 | 208 | 91 | 132 / 97 / 93 |
| japanese-splade-v2 | JaCWIR | no cap | 84 | 37 | 39 / 38 / 38 |
|  |  | 64 / 256 | 87 | 40 | 47 / 39 / 39 |

- **Most of the time of a whole query is its encoding.** Encoding takes 70 to 122 ms on four threads for the muscari-ja models and 31 to 42 ms for japanese-splade-v2, against about 3 ms at most (mean) for a search in the table above.
- **The engine's share cannot be read from this table.** On four threads the same encoding took different times in different runs (84 and 122 ms for the SAE model on JaCWIR), more than any search takes, and japanese-splade-v2's whole query is sometimes faster than its encoding alone. On one thread the encoding of the same queries differed by about 3 ms at most between runs. The row marked † is from the second machine; on the first it was 210 and 90 ms for the encoding and 109 ms for the whole query with Qdrant.

## OpenSearch and Elasticsearch

Measured in December 2026 on one set, JaGovFaqs (22,794 documents, 2,048 queries, a test task of these models), with vectors encoded beforehand at 512 tokens, those of the SAE model on a GPU and those of the vocabulary model on a processor. OpenSearch 3.10.1 held the weights in a `rank_features` field, searched with `neural_sparse` and the query's weights; Elasticsearch 9.6.0 in a `sparse_vector` field with pruning turned off. The requests are those of `examples/search_lucene.py`. A rule was fixed beforehand: an engine is confirmed if its nDCG@10 is within 0.002 of an exact search over the same vectors.

| nDCG@10 (share of the exact top 10) | Exact | OpenSearch 3.10.1 | Elasticsearch 9.6.0 |
| --- | ---: | ---: | ---: |
| muscari-ja-310m-sae, 64 / 256 | 0.7294 | 0.7293 (99.9%) | 0.7293 (99.9%) |
| muscari-ja-310m-vocab, no cap | 0.7331 | 0.7331 (99.9%) | 0.7332 (99.9%) |
| the same, 64 / 256 | 0.7134 | 0.7130 (99.9%) | 0.7132 (99.9%) |

- **Both engines are confirmed** for both models. No value is more than 0.0004 from the exact one.
- **Equal scores move the value more than the engines do.** 1,123 documents of the set share their text with another one, so they have the same score. The table puts documents with equal scores in the order of the corpus, as the two engines nearly always do. In the reverse order the exact value of the first row is 0.7277, and between the worst and the best order it runs from 0.7244 to 0.7328.
- **The engines' scores are slightly lower than the exact ones**, by 0.1% to 0.25% over 50 hits of each model. Elasticsearch [keeps 9 significant bits](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/sparse-vector) of a weight, and OpenSearch gave the same scores.
- **The helper functions of Sentence Transformers 6.3.0**, with the SAE model: `semantic_search_opensearch` gave the values of the table. `semantic_search_elasticsearch` does not score by the dot product; it returned 84% of the exact top 10, and its nDCG@10 was 0.7242.
- **Time**: for the SAE model, on 8 virtual cores of an AMD EPYC 4564P, a search for 10 documents took a median of 1.4 ms in both engines, the client included, with the index merged into one segment. Encoding a query took 83 ms on four threads.

## Hardware

One NVIDIA RTX 4090 per run. A pilot run took 57 to 61 minutes with the SAE head and 67 to 75 minutes with the vocabulary head, evaluation included; the final runs about 3.1 to 3.5 seconds per step with the SAE head and 3.6 to 4.1 with the vocabulary head.
