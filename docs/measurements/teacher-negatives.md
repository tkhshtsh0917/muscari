# A dense teacher and mined negatives

After the [variants](variants.md), 13 more short runs with the SAE head asked whether two other changes would close the gap to the dense ruri-v3-310m on dev-jagov, the selection set from JaGovFaqs: negatives mined with the published SAE model, and the KL divergence to the dense model's own scores. Neither met the rule written before the runs were read. With the teacher's temperature set by a rule fixed beforehand, 0.05, the KL term cost 0.093 nDCG@10 on that set; with a sharper teacher, 0.02, tried afterwards under the same rule, the runs were level with the references. The runs with KL had fewer non-zero weights and a higher FLOPS than the references. Three of the four runs with mined negatives were stopped by the [divergence guard](../guides/train-retriever.md#a-run-that-diverges), and one run with KL lost ground without an alarm. A later run with a teacher alone, without the contrastive loss, was worse than its reference too. This page gives a check made before training, the runs, the rule and the results.

## Before training: the reranker against the dense model

In the pilot runs of the muscari-ja models, adding the KL divergence to the scores of the reranker cl-nagoya/ruri-v3-reranker-310m lowered dev-jagov ([What the rules gave](muscari-ja.md#what-the-rules-gave)). Whether that reranker itself ranks the set worse than the dense model was measured first: ruri-v3-310m ranks the 22,794 answers for each of the 2,000 questions of dev-jagov, and the reranker reorders the first 100 (both at 512 tokens, the reranker in bfloat16). The questions are split as on the [variants](variants.md#where-the-sparse-models-lose) page, by whether BM25 finds a relevant document in its first 10.

| Questions of dev-jagov | ruri-v3-310m | Its first 100, reordered by the reranker | Difference |
| --- | ---: | ---: | --- |
| All 2,000 | 0.804 | 0.806 | +0.003 (−0.008 to +0.013) |
| The 491 on which BM25 misses | 0.486 | 0.443 | −0.043 (−0.072 to −0.014) |
| The other 1,509 | 0.907 | 0.924 | +0.017 (+0.007 to +0.028) |

The reading written beforehand used the first row only: a reranker more than 0.01 below the dense model would have explained the earlier loss by the teacher itself. It is not below. The split was computed in the same run, but no reading had been written for it, and the intervals (the questions resampled 10,000 times) were computed after the values had been read: the reranker is the weaker of the two on the quarter of the questions that holds two thirds of the SAE references' gap to the dense model, and the stronger on the rest. The runs below take the dense model as their teacher, which had been planned either way; a run with the reranker at another temperature was considered and not made.

## The runs

The settings are those of the SAE references of the [variants](variants.md#the-runs): ruri-v3-pt-310m, the published SAE of the encoder, frozen, with its 27 most frequent latents masked, 2,000 steps of 16 queries with a positive and four negatives each, at most 512 tokens, learning rate 2e-5, the contrastive scores multiplied by 0.2, a FLOPS weight of 3e-3, float32. The references are the three runs of that page with seeds 43 to 45. They were trained with muscari 0.2.0 and the 13 new runs with 0.2.1, which does not change training; the reference of seed 43, started again under 0.2.1 and stopped after two logged windows, gave contrastive losses of 0.302 and 0.250 against 0.301 and 0.233 in the original run (training on the GPU is not bit for bit reproducible here). The new runs used `--divergence-guard stop`.

| Variant | Negatives | Loss | Seeds |
| --- | --- | --- | --- |
| Reference | those of the muscari-ja models | contrastive | 43 to 45 (the runs of the variants page) |
| Mined negatives | mined with muscari-ja-310m-sae | contrastive | 43 to 46 |
| Dense teacher, 0.05 | those of the muscari-ja models | contrastive and KL, teacher temperature 0.05 | 43 to 45 |
| Mined negatives and dense teacher, 0.05 | mined | contrastive and KL, teacher temperature 0.05 | 43 to 45 |
| Dense teacher, 0.02 | those of the muscari-ja models | contrastive and KL, teacher temperature 0.02 | 43 to 45 |

**Mined negatives.** For each of the 300,460 training rows, [muscari-ja-310m-sae](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-sae) retrieves the 50 nearest passages for the row's query: for the Wikipedia rows among the positives and negatives of those rows (584,599 passages), for the web FAQ rows and the web page rows among the collections their earlier negatives had been mined from, together with the rows' own passages (344,061 and 399,996). A candidate is dropped if it is the row's positive, compared after normalisation, or if ruri-v3-310m gives it a cosine above 0.95 times the positive's, a filter against false negatives. Four of the rest are drawn at random. A row left with fewer than four is filled up from its earlier negatives.

| Rows | Count | Candidates dropped as too close, per row | Rows filled up | New negatives that were also earlier negatives, per row (those filled up included) |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia question answering | 120,184 | 10.5 | 4.7% | 0.23 |
| Web FAQ | 90,138 | 9.9 | 7.1% | 0.26 |
| Web pages with synthetic queries | 90,138 | 10.0 | 3.5% | 0.12 |

**The dense teacher.** Every row's positive and negatives get the cosine of ruri-v3-310m to the query (512 tokens, its prompts, bfloat16), and the KL divergence between the model's scores of those five passages and the teacher's is added with weight 1 (`--distill-weight 1`). The model's scores enter both terms multiplied by 0.2, since the student temperature defaults to the inverse of `--loss-scale`; the teacher's cosines are divided by `--teacher-temperature`. The temperature was set by a rule written before the scores existed: of 0.01, 0.02, 0.05 and 0.1, the one for which the median probability the teacher gives the positive, among the five passages, is nearest to 0.7. That was 0.05 for both sets of negatives (a median of 0.58 with the earlier negatives and 0.61 with the mined ones; 0.02 gives 0.94 and 0.95).

**The sharper teacher.** The variant at 0.02 was planned after the first three had been read, to test one explanation of their result ([What the temperature changes](#what-the-temperature-changes)). Its rule is the same and was fixed before its runs, with one addition: seed 43 ran first, and the other two only if it was not more than 0.010 below its reference on dev-jagov. It was 0.009 above.

Every model was evaluated as on the variants page, on dev-ft7 and dev-jagov at 512 tokens, with and without vectors cut to 64 / 256 weights. The rule read no test set. Mintaka, a test task of the published models ([JMTEB-lite](muscari-ja.md#jmteb-lite); 2,312 questions, at 512 tokens with this toolkit's evaluation code), was also scored after each new run, as a record: 0.257 to 0.262 with the teacher at 0.02, 0.218 to 0.236 at 0.05, 0.224 to 0.238 with both changes, and 0.254 for the run with mined negatives that finished (0.241 to 0.263 for the three stopped ones, with the model of the alarm). It entered no rule and no choice, and the references were not scored on it, so these runs give nothing to compare the values with.

## The rule and the results

A variant would have been taken further if, against the references of the same seeds, dev-jagov without a cap was higher by at least 0.015 with an interval above 0, and dev-ft7 was not lower by more than 0.005. The interval resamples the seeds and the questions (10,000 times, 95%). A seed whose run the guard stopped is left out with its pair; with fewer than two pairs left, seed 46 is added to the variant and to the reference.

| Variant | Seeds compared | dev-jagov, no cap | Per seed | dev-ft7 | dev-jagov at 64 / 256 | Met |
| --- | --- | --- | --- | ---: | ---: | --- |
| Mined negatives | 43 alone | not read | | | | no |
| Dense teacher, 0.05 | 43, 44, 45 | −0.093 (−0.110 to −0.076) | −0.100, −0.104, −0.077 | +0.004 | −0.091 | no |
| Mined negatives and dense teacher, 0.05 | 43, 44, 45 | −0.097 (−0.187 to −0.041) | −0.043, −0.193, −0.056 | −0.032 | −0.094 | no |
| Dense teacher, 0.02 | 43, 44, 45 | +0.002 (−0.008 to +0.012) | +0.009, −0.005, +0.003 | +0.009 | +0.004 | no |

- **Mined negatives.** The runs of seeds 44 and 45 were stopped by the guard, so seed 46 was added, and it was stopped too ([The runs that were stopped](#the-runs-that-were-stopped)). The rule said nothing beyond seed 46. Before any evaluation value was read it was decided to add no further seed and to count the variant as not read: it was not measured, which is not the same as not helping. The one pair left, seed 43, differs by −0.006 on dev-jagov and +0.002 on dev-ft7. The reference of seed 46 was no longer needed and was ended unfinished.
- **Dense teacher, 0.05.** All three seeds lost 0.08 to 0.10 on dev-jagov (the t interval over the seeds is −0.129 to −0.058) while dev-ft7 did not move. On the 491 questions on which BM25 misses the loss was 0.059, on the others 0.105, without intervals: the teacher did not help where the dense model is furthest ahead.
- **Mined negatives and dense teacher, 0.05.** Seed 44 lost 0.19 on dev-jagov and 0.09 on dev-ft7 in a run that went wrong partway without an alarm (below). The rule leaves out only pairs with an alarm, so that seed stays in the comparison. The other two seeds lost 0.043 and 0.056 on dev-jagov (0.050 on average, and 0.003 on dev-ft7), and the t interval over the three seeds, −0.304 to +0.109, spans 0.
- **Dense teacher, 0.02.** Level with the references on dev-jagov; the t interval over the three seeds is −0.016 to +0.021. On the questions on which BM25 misses the difference was +0.006, on the others +0.001. dev-ft7 was 0.009 higher, without an interval.

Every run, nDCG@10 without a cap and then at 64 / 256:

| Variant | Seed | dev-ft7 | dev-jagov | Stopped by the guard at step |
| --- | ---: | --- | --- | ---: |
| Reference | 43 | 0.7755 / 0.7817 | 0.7665 / 0.7633 | |
| Reference | 44 | 0.7831 / 0.7881 | 0.7725 / 0.7658 | |
| Reference | 45 | 0.7839 / 0.7856 | 0.7622 / 0.7627 | |
| Mined negatives | 43 | 0.7773 / 0.7771 | 0.7603 / 0.7643 | |
| Mined negatives | 44 | 0.6143 / 0.6138 | 0.6701 / 0.6684 | 700 |
| Mined negatives | 45 | 0.6986 / 0.6985 | 0.7106 / 0.7130 | 1,300 |
| Mined negatives | 46 | 0.4804 / 0.4834 | 0.4937 / 0.4890 | 900 |
| Dense teacher, 0.05 | 43 | 0.7829 / 0.7818 | 0.6668 / 0.6659 | |
| Dense teacher, 0.05 | 44 | 0.7885 / 0.7857 | 0.6690 / 0.6672 | |
| Dense teacher, 0.05 | 45 | 0.7821 / 0.7808 | 0.6852 / 0.6851 | |
| Mined negatives and dense teacher, 0.05 | 43 | 0.7769 / 0.7770 | 0.7234 / 0.7238 | |
| Mined negatives and dense teacher, 0.05 | 44 | 0.6935 / 0.6928 | 0.5795 / 0.5799 | |
| Mined negatives and dense teacher, 0.05 | 45 | 0.7759 / 0.7767 | 0.7057 / 0.7060 | |
| Dense teacher, 0.02 | 43 | 0.7902 / 0.7847 | 0.7759 / 0.7750 | |
| Dense teacher, 0.02 | 44 | 0.7933 / 0.7909 | 0.7671 / 0.7642 | |
| Dense teacher, 0.02 | 45 | 0.7871 / 0.7859 | 0.7650 / 0.7655 | |

A stopped run was evaluated with the model of the step of its alarm.

## What the temperature changes

The teacher's softmax over a row's positive and four negatives, on the 300,460 rows with the earlier negatives:

| Teacher temperature | Median probability of the positive | Mean of −log of that probability | Rows in which it is above 0.99 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.373 | 1.033 | 0% |
| 0.05 | 0.580 | 0.663 | 0% |
| 0.03 | 0.803 | 0.414 | 0.2% |
| 0.02 | 0.939 | 0.289 | 17.4% |
| 0.01 | 0.999 | 0.219 | 66.3% |

The rule's grid was 0.01, 0.02, 0.05 and 0.1. The row for 0.03 is shown for the shape; it was not on the grid and was not run.

The teacher's cosines lie close together: the positive is on average 0.069 above the best of its four negatives. At 0.05 the teacher therefore gives the positive little more than half and spreads the rest over the negatives. The contrastive loss pulls the same scores the other way. The model's scores enter both terms with the same factor, so a model that copied the teacher exactly would have a contrastive loss of at least the third column, 0.66 at 0.05 and 0.29 at 0.02 (at least, because the contrastive loss also counts the other passages of the batch). The references end at 0.15 to 0.18 (the last window of 100 steps). The runs at 0.05 with the earlier negatives ended at 0.44 to 0.48 and those at 0.02 at 0.24 to 0.27: with the soft teacher the contrastive loss stayed at nearly three times the references' value.

The teacher scores a negative at least as high as the positive in 6.4% of the rows (3.1% with the mined negatives), whatever the temperature. At 0.02, where the target is close to the label in most rows, the loss of 0.093 was gone and nothing was gained. This fits the reading that the harm at 0.05 came from the softness of the target and not from the teacher's disagreement with the labels; it is one comparison of two temperatures. Before the runs at 0.02, the third column was used to predict their final contrastive loss (0.20 to 0.30) and their difference to the references on dev-jagov (−0.03 to 0); the first held and the second was slightly low.

`muscari.evaluation.diagnostics.teacher_report`, which `--diagnose` runs on the first training rows, reports the same softmax for the temperature given: the mean probability of the positive, the entropy and the share of rows above 0.99.

## Fewer non-zero weights, more FLOPS

Means over the three runs of a variant; FLOPS, the sum over the dimensions of the share of queries times the share of documents in which the dimension is non-zero, with its lowest and highest run:

| Variant | Set | Vectors | nDCG@10 | Non-zero, query / document | FLOPS |
| --- | --- | --- | ---: | --- | --- |
| Reference | dev-ft7 | no cap | 0.781 | 83 / 336 | 2.60 (2.38 to 2.86) |
| | | 64 / 256 | 0.785 | 62 / 233 | 1.17 (1.07 to 1.25) |
| | dev-jagov | no cap | 0.767 | 100 / 168 | 6.08 (5.09 to 7.43) |
| | | 64 / 256 | 0.764 | 63 / 165 | 3.75 (3.05 to 4.46) |
| Dense teacher, 0.02 | dev-ft7 | no cap | 0.790 | 60 / 231 | 3.22 (2.89 to 3.52) |
| | | 64 / 256 | 0.787 | 55 / 206 | 2.54 (2.31 to 2.68) |
| | dev-jagov | no cap | 0.769 | 67 / 113 | 8.52 (8.04 to 9.37) |
| | | 64 / 256 | 0.768 | 58 / 113 | 7.37 (7.01 to 7.97) |
| Dense teacher, 0.05 | dev-ft7 | no cap | 0.784 | 52 / 215 | 7.18 (7.07 to 7.41) |
| | | 64 / 256 | 0.783 | 50 / 195 | 6.56 (6.36 to 6.93) |
| | dev-jagov | no cap | 0.674 | 53 / 82 | 11.81 (11.42 to 12.22) |
| | | 64 / 256 | 0.673 | 50 / 82 | 11.50 (11.30 to 11.66) |

- With the teacher at 0.02 the vectors have about a third fewer non-zero weights than the references' at a level accuracy, and a higher FLOPS: by 24% on dev-ft7 and 40% on dev-jagov without a cap, and about twice as high at 64 / 256. The softer teacher goes further the same way. The weights move onto fewer dimensions that more texts share, so an index would hold fewer entries and an exact search would read more of them. The pilot runs of the muscari-ja models, with a reranker as teacher, had the higher FLOPS too ([Pilot runs](muscari-ja.md#pilot-runs): 5.2 to 5.5 with KL against 2.9 to 3.4 without, on dev-ft7), with fewer weights per query (65 against 83) and as many per document.
- The references reach fewer weights by the cap alone on the queries of both sets and on the documents of dev-ft7: at 64 / 256 their S, the mean of the two sets, is 0.7745 against 0.7739 without a cap, and their FLOPS falls to 45% (dev-ft7) and 62% (dev-jagov). The answers of dev-jagov have 168 weights on average, so the cap of 256 hardly touches them: 165, against 113 with the teacher at 0.02. A lower document cap was not evaluated on these models. Where the cap reaches, cutting the vectors of a model trained with the contrastive loss needs no teacher and no further training, and lowers FLOPS instead of raising it.
- How long a search takes was not measured for these runs; their models were not kept.

How far the cap can go was measured on the published muscari-ja-310m-sae, with the vectors stored for [the search times](muscari-ja.md#searching) on MIRACL (Lite; 860 queries, 105,064 documents), a test set of that model on which nothing is chosen here. Each document keeps its largest weights up to the cap, the queries are not cut, and the search is exhaustive:

| Document cap | Non-zero per document | FLOPS | nDCG@10 | Difference from no cap |
| ---: | ---: | ---: | ---: | --- |
| none | 304 | 1.87 | 0.692 | |
| 256 | 230 | 1.47 | 0.691 | −0.001 (−0.005 to +0.004) |
| 224 | 208 | 1.35 | 0.688 | −0.004 (−0.010 to +0.002) |
| 192 | 184 | 1.20 | 0.682 | −0.010 (−0.017 to −0.002) |
| 160 | 156 | 1.03 | 0.666 | −0.025 (−0.035 to −0.016) |
| 128 | 127 | 0.84 | 0.650 | −0.042 (−0.053 to −0.030) |
| 64 | 64 | 0.42 | 0.555 | −0.136 (−0.153 to −0.120) |

The interval resamples the queries. A third fewer weights per document cost 0.004 here, and half of them 0.025. With the queries also cut to 64 weights (60 on average instead of 72), nDCG@10 without a document cap is 0.694, and the differences to it are within 0.003 of those in the table. This is another model, the checkpoint of step 8,800 of a run of 32 queries per step, and another set than the runs above.

## The runs that were stopped

Three of the four runs with mined negatives and the contrastive loss alone were stopped by the guard, whose default raises an alarm when the mean of a window of 100 steps is at least 2.0 times the lowest earlier one:

| Seed | Lowest window before | Window of the alarm | dev-ft7 / dev-jagov at the alarm | The 200 development questions at the alarm |
| ---: | --- | --- | --- | ---: |
| 44 | 0.170 at step 400 | 0.739 at 700 | 0.614 / 0.670 | 0.887 |
| 45 | 0.148 at 1,100 | 0.572 at 1,300 | 0.699 / 0.711 | 0.898 |
| 46 | 0.168 at 500 | 0.349 at 900 | 0.480 / 0.494 | 0.736 |

Seed 43, which finished, scored 0.777 / 0.760, and 0.937 on the 200 development questions each run reports. All three were below that when they were stopped, seed 45 the least. By the definition the page [Runs that diverged](divergence.md#the-runs) uses for its 68 runs, below 0.9 times the best run on those development questions, only seed 46 is broken (0.79 times seed 43; the other two 0.95 and 0.96): the guard stopped the other two before they had lost that much. The run of seed 46 was stopped at a window mean of 0.35, a third of the 1.0 that marks a break on the page [Runs that diverged](divergence.md#runs-since-the-rule-was-chosen), and had already lost the most.

For seeds 44 and 46 the checkpoints from before the alarm were kept, without the optimiser's state. They were measured as in [Inside a broken run](divergence.md#inside-a-broken-run), on the same 12 documents of the JaGovFaqs selection set, cut to 192 tokens (1,134 tokens in all): the share of tokens on which the feed-forward block of layer 15 writes a value beyond ±100 into dimension 578 of the residual stream. The reading was fixed before the measurement: the same kind of break as on that page if the share is 0.5 or more at the checkpoint of the alarm.

| Seed | Share at the saved steps before the alarm | At the alarm |
| ---: | --- | ---: |
| 44 | 0.025 at step 200, 0.025 at 400, 0.313 at 600 | 0.639 at 700 |
| 46 | 0.024 at 400, 0.028 at 600, 0.031 at 800 | 0.795 at 900 |

By that reading both runs were breaking in the same way. The last stage described on that page, the final states of all tokens becoming nearly the same, had not been reached. Measured here in the same way, the mean cosine of the tokens' final states to their mean is 0.95 in the broken model of that page and 0.89 in its healthy one, both at step 2,000, and was 0.82 to 0.89 between steps 300 and 500 in its three runs that were saved every 25 steps and did not break. At the alarm it was 0.82 in the run of seed 44, inside that range (0.79 to 0.81 at its earlier checkpoints), and 0.90 in that of seed 46, just above it (0.81 to 0.82 before). In the run of seed 44 the spread was visible at step 600, when the loss showed nothing (the window ending there was 0.192); in that of seed 46 it was not visible at step 800, 100 steps before the alarm. The checkpoints of seed 45 were deleted with the run's folder before they could be copied, so that run was not examined. A run stopped at its alarm cannot show whether its loss would have come back, as it did in one run with KL (below). Without the optimiser's state no run could be continued from before a break, so what sets one off was not tested.

So two of the four runs were breaking in the way seen before when they were stopped, and a third was stopped at an alarm without being examined. Of the earlier runs of this head with the contrastive loss alone, 6 of 35 broke, or 6 of the 26 that were set to run 2,000 steps or more ([Runs that diverged](divergence.md)). At those rates two or more of four would break in 14% to 23% of such groups of four, and three or more in 2% to 4%. The earlier runs were counted by their loss or by what they scored after training, and these by a measurement inside a stopped run, so the counts are not like for like; the comparison was also made after the counts were seen. These four runs do not establish that mined negatives make a break more likely. The mined negatives were not harder for the model during training by one measure: the lowest window of the contrastive loss up to step 600 was 0.17 to 0.19 with them and 0.21 to 0.23 in the references. Whether that, or anything else about them, makes a break more likely is not known.

None of the nine runs with KL raised an alarm. One of them went wrong all the same: with mined negatives, the teacher at 0.05 and seed 44, the windows ending at steps 1,300 and 1,400 were 0.709 and 0.712 against a lowest 0.400 at step 1,100, a ratio of 1.77 and so under the 2.0 of the rule. The window after was back at 0.446, and the last ones were at 0.51 to 0.54. After training it scored 0.693 / 0.580 on the selection sets against 0.777 / 0.723 and 0.776 / 0.706 for the other two seeds, and 0.821 on the 200 development questions it reports against 0.916 for the best of the three, 0.896 times as much (0.868 times the best of all nine runs with KL): inside the definition of a broken run that the page [Runs that diverged](divergence.md#the-runs) uses for its 68 runs, though no window of its loss passed 1.0. A rule of 1.5 times the lowest window and 0.10 above it, G1 on that page, raises an alarm at step 1,300 when the guard is replayed on the logged losses; on the other 12 runs it raises the same three alarms at the same steps as the default and no other. Checkpoints were kept only for runs with an alarm, so what this run did inside is not known.

## A teacher alone

One more run, on 24 December 2026, left the contrastive loss out. Wherever the runs above and the pilot runs of the muscari-ja models used a KL term, it was added to that loss. For a [multi-vector model](https://tkhshtsh0917.github.io/astilbe/reproduce/#the-weight-of-the-contrastive-term) trained on the same rows, dropping it had helped.

The settings are those of the references, with `--contrastive-weight 0`, `--distill-weight 1` and `--teacher-temperature 4`. The teacher is the reranker cl-nagoya/ruri-v3-reranker-310m, whose scores are in the training file. At that temperature it gives the positive a median probability of 0.86 among the five passages, between the two temperatures of the dense teacher above. The run used muscari 0.2.1 and seed 43.

The rule was fixed before the run. S is the mean of dev-ft7 and dev-jagov without a cap. Two more seeds would follow if S was not more than 0.010 below the reference of seed 43. If it was, the run would still have been looked into if Recall@10 on a synthetic set of 50,000 job postings, for queries with several conditions, reached 0.62. That set is not published.

| | Teacher alone | Reference, seed 43 | Difference |
| --- | ---: | ---: | ---: |
| dev-ft7, no cap | 0.7844 | 0.7755 | +0.009 |
| dev-jagov, no cap | 0.7343 | 0.7665 | −0.032 (−0.042 to −0.022) |
| S, no cap | 0.7594 | 0.7710 | −0.012 |
| S, 64 / 256 | 0.7609 | 0.7725 | −0.012 |
| dev-jagov, the 491 questions on which BM25 misses | 0.277 | 0.386 | −0.109 |
| dev-jagov, the other 1,509 | 0.883 | 0.890 | −0.007 |

- **The rule ended it there.** S was 0.012 below the reference, and Recall@10 on the job postings was 0.311. The published SAE model reaches 0.521 on them; it was trained longer and at another length, so that comparison is only a rough one.
- **The loss sits in the questions that share no words with their answer.** The model copied the teacher's order of the five passages well: its KL loss fell from 0.454 to 0.051. A row of five passages does not show the model the rest of the corpus, and the contrastive loss does show it the other rows of the batch. That may be the reason; it was not tested.
- **FLOPS rose again**: 5.6 on dev-jagov at 64 / 256, against 3.05 to 4.46 for the references.
- This is one seed of one head, at one temperature. The interval resamples the questions only.

## What this does not show

- All runs are 2,000 steps of 16 queries with the SAE head; the vocabulary head was not run. The points below are about the 13 runs, not the later one with a teacher alone. Two temperatures of one teacher were tried, both with weight 1 and with the KL divergence only. The rule that chose 0.05 was this project's own, and 0.02 was chosen after the first results.
- The mined negatives were not measured: one pair of runs is left. Nor does that pair show that harder negatives would not help, since by the training loss these were not harder; one depth, one filter and one mining model were tried.
- "Level" for the teacher at 0.02 is a bootstrap interval of −0.008 to +0.012 over three seeds; the t interval over the seeds, −0.016 to +0.021, does not exclude the 0.015 the rule asked for.
- The references were trained with the release before the one the new runs used, and only the first two windows of one seed were compared between the two.
- The teacher, ruri-v3-310m, was fine-tuned on the dataset that the Wikipedia rows and dev-ft7 were taken from, so it has probably seen those rows and questions. Its softmax in the table mixes rows it was trained on with rows it was not, and the 0.009 on dev-ft7 with the teacher at 0.02 may owe something to that.
- The pools the negatives were mined from were not checked against the selection sets, as for the earlier negatives ([The training data and the evaluation sets](muscari-ja.md#the-training-data-and-the-evaluation-sets)).
- Mining and scoring were done with scripts that are not in this repository; training used only options of the retrieval example.
- Mintaka was scored for the new runs only; without the references it says nothing about these changes.
- The counts of FLOPS and non-zero weights are statistics of the evaluation; no index was built and no search timed for these models. The table of document caps is another model on another set.
- Of the three stopped runs, two were examined inside; whether the third was breaking in the same way, and whether any of them would have recovered, is not known. The run that went wrong without an alarm was not examined inside either.
