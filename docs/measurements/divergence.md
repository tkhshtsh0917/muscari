# Runs that diverged

Some runs of the retrieval example break partway through: the contrastive loss jumps, the texts come to share a few dimensions, and the evaluation after training ends far below the other seeds. This page counts how often that happened in this project's runs, how the rule of the [divergence guard](../guides/train-retriever.md#a-run-that-diverges) was chosen, and what one broken model does inside. What sets a break off during training is not known.

## The runs

The 68 runs whose training logs were at hand when the guard was set, each of at least 800 steps, with the contrastive loss logged every 100 steps, at every step in the runs that watched for a break (averaged here over 100 steps) and every 550 steps in the two final runs of the muscari-ja models. Runs on the 30M encoders and shorter runs are not among them.

| Runs | Encoder | SAE, contrastive | SAE, with KL | Vocabulary, contrastive | Vocabulary, with KL | Broken |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| The heads compared, the probability threshold and capacity ([Retrieval training](retrieval.md), [Probability threshold](probability-head.md), [Capacity](capacity.md)) | modernbert-ja-310m | 6 | | 9 | | 0 |
| The pilot and final runs of the [muscari-ja models](muscari-ja.md) | ruri-v3-pt-310m, modernbert-ja-310m | 4 | 7 | 4 | 5 | 1 |
| [Variants after the muscari-ja models](variants.md) | ruri-v3-pt-310m | 16 | | 9 | | 3 |
| Runs logged at every step to watch for a break | ruri-v3-pt-310m | 8 | | | | 1 |
| All | | 34 | 7 | 22 | 5 | 5 |

All runs used batches of 16 queries and 2,000 steps, except the two final runs (32 queries, 11,000 steps) and six of the runs logged at every step (800 steps, the stretch in which the breaks began). The SAE head of the modernbert-ja-310m runs is either mahiyama's SAE of that encoder or the one trained here; that of the ruri-v3-pt-310m runs is the published SAE of that encoder with its most frequent latents masked. The runs of the muscari-ja models read at most 256 tokens, the later runs on ruri-v3-pt-310m 512.

A run counts as broken when its nDCG@10 after training, on the development set it reports (JQaRA's development split for the first group, 200 development questions for the next two), is below 0.9 times that of the best run of its group, head and loss. The runs logged at every step are judged by the probe they record every 100 steps: broken when the documents of the last probe have fewer than 100 non-zero weights.

## The five broken runs

All five used the SAE head of ruri-v3-pt-310m with the contrastive loss alone: 5 of the 28 such runs on that encoder (the 4 of the muscari-ja models, 16 of the later comparison and 8 logged at every step). None of the 6 such runs on modernbert-ja-310m broke, nor any of the 7 SAE runs with KL or the 27 vocabulary runs.

Means of the contrastive loss over windows of 100 steps:

| Run | Lowest window before the break | First window that rose | Alarm of the 2.0 rule | First window above 1.0 | After training |
| --- | --- | --- | ---: | ---: | --- |
| Pilot, seed 42, 256 tokens | 0.314 at step 500 | 0.514 at 600 | 800 | 1,000 | nDCG@10 0.24 |
| Later comparison, a variant, seed 45 | 0.234 at 300 | 0.717 at 500 | 500 | 900 | 0.76, partly broken |
| Later comparison, the reference setting, seed 42 | 0.234 at 200 | 0.456 at 400 | 700 | 1,200 | 0.005 |
| Later comparison, the SAE encoder trained, seed 43 | 0.241 at 200 | 0.536 at 500 | 500 | 1,500 | 0.013 |
| Logged at every step, seed 43, a run of 2,000 steps ended at step 800 | 0.243 at 200 | 2.082 at 500 | 500 | 500 | documents with fewer than 100 non-zero weights |

The loss rose first in the windows ending at steps 400 to 600, that is between steps 300 and 600. The runs logged at every step did not repeat the others seed for seed: the reference setting with seed 42 broke in the later comparison and not when run again, and seed 43 broke when run again and not in the comparison. Training on the GPU was not bit for bit reproducible here; the losses of two runs with the same seed differed from step 40 on.

## The rule

Four rules were written down before these logs were checked against them; the breaks themselves had been seen before, and G0's level and steps were taken from them. Each rule looks at the means of windows of 100 steps after the learning-rate warmup (the first 5% of the steps); G1 to G3 compare a window with the lowest earlier one, G0 is a fixed level:

| Rule | Alarm when the window mean is | Runs it applies to | False alarms | Missed |
| --- | --- | ---: | ---: | ---: |
| G0 | at least 0.40, between steps 300 and 800 | 28 (the SAE head with the contrastive loss alone, on both encoders) | 0 | 0 |
| G1 | at least 1.5 times the lowest and 0.10 above it | 62 | 3 | 0 |
| G2 | at least 1.3 times the lowest and 0.05 above it | 62 | 18 | 0 |
| G3 | at least 2.0 times the lowest | 62 | 1 | 0 |

The counts are for the 62 runs before the six runs of 800 steps, which were added after the rule was chosen and raised no alarm under any rule. G0 is tied to the steps and the loss level of one setting. Of the rules that apply to every run, G3 raised the fewest false alarms; it is the default of the guard. Its false alarm came at step 1,000 of a vocabulary run on modernbert-ja-310m whose loss had dipped to 0.129 in one window and was back at 0.264 in the next. It caught four of the five breaks before the window mean passed 1.0 and the fifth in the same window.

What this does not show: only one setting broke, so it is not known whether other heads or losses break, or whether a break of theirs would look the same. The rule was chosen on the same runs it is counted on, and windows of 100 steps were the only ones tried (550 in the two final runs, which were logged no more often).

The two final runs of the published models, 11,000 steps each and among the 62, were trained before the guard existed. Replayed on their logged means of 550 steps, neither G3 nor G1 raises an alarm: the highest ratio of a window mean to the lowest earlier one was 1.05 for the SAE head and 1.04 for the vocabulary head. A window of 550 steps can average away a jump that a window of 100 would show, so this says only that no lasting jump was logged.

## Runs since the rule was chosen

Seven more runs of the SAE head of ruri-v3-pt-310m with the contrastive loss alone, at 512 tokens, each logged at every step. Here a run counts as broken when a window mean of 100 steps passes 1.0, as in every break above:

- Four runs of 2,000 steps (seeds 42 to 45) in which the masked latents were also kept out of each token's top-k selection, to test whether they draw a break in. Seed 43 broke: the window ending at step 500 rose to 0.642 from a lowest 0.233, and the next one was 3.37. After the warmup the others stayed below 0.3. G3 raised its alarm at step 500 in the broken run and none in the others. After training, seed 43 scored 0.355 and 0.278 on the two selection sets of the [variants](variants.md), against 0.78 and 0.76 for the others; its last probe still had about 110 non-zero weights per document, so the probe criterion above would not have marked it. The selection without the masked latents did not prevent the break. The mean of the three that did not break (seeds 42, 44 and 45) was within 0.004 of the mean of the three SAE references of the variants (seeds 43 to 45) on both selection sets, without an interval.
- Three runs of seed 43 with checkpoints every 25 steps from step 300 to 500, meant to catch a break as it began; they were stopped at step 600 by plan. None broke and G3 raised no alarm. They cover only the first 600 steps: two of the five alarms in the table above came at steps 700 and 800.

Thirteen further runs of 2,000 steps, those of [A dense teacher and mined negatives](teacher-negatives.md#the-runs-that-were-stopped), were trained with the guard set to stop. A stopped run ends at its alarm, so its window means cannot go on to pass 1.0, and it is not known whether its loss would have come back:

- Four runs with the contrastive loss alone and negatives mined with the published SAE model (seeds 43 to 46). G3 stopped three of them, at steps 700, 1,300 and 900, at window means of 0.74, 0.57 and 0.35 against lowest earlier ones of 0.15 to 0.17. The models of those steps scored 0.48 to 0.70 and 0.49 to 0.71 on the two selection sets, against 0.78 and 0.76 for the run that finished. On the 200 development questions they scored 0.95, 0.96 and 0.79 times that run, so only the last is broken by the definition of the 68 runs above. For two of the three the checkpoints before the alarm were kept. At the alarm the feed-forward block of layer 15 wrote a value beyond ±100 into dimension 578 on 64% and 79% of the tokens of the 12 documents used below, against 2% to 3% at the earlier checkpoints, which is the first part of what the broken model below shows; in one of the two it was at 31% one hundred steps before the alarm. The final states of the tokens had not become nearly the same (a mean cosine to their mean of 0.82 and 0.90, against 0.95 in that model, 0.89 in the healthy one, and 0.82 to 0.89 between steps 300 and 500 of the three runs above that did not break).
- Nine runs with the KL divergence to a dense teacher added to the loss. None raised an alarm. In one of them the window means went from a lowest 0.400 to 0.709 and 0.712, a ratio of 1.77, and back to 0.446. No window passed 1.0, the mark used in this section. After training it scored 0.896 times the best of its three seeds on its 200 development questions, which is inside the definition of a broken run used for the 68 runs above, and 0.09 and 0.19 below its reference on the two selection sets. G3 did not see it. G1, replayed on the logged losses, raises an alarm at step 1,300; on the other 12 runs it raises the same three alarms as G3, at the same steps, and no other. It is the first run with a KL term that is broken by the definition of the 68 runs, and the first such run that the default of the guard missed. Its checkpoints were not kept.

Six runs of a rebuild of the pilot runs, three per head with seeds 42 to 44 (the [data folder's README](https://github.com/tkhshtsh0917/muscari/tree/main/examples/muscari_ja_data#a-rebuild-with-todays-code) tells how they were made), were trained with the guard set to stop. None raised an alarm, and none broke by the 1.0 mark of this section. One of the pilot runs they repeat, the SAE head's seed 42, had broken.

## Inside a broken run

The broken run of the four above (seed 43) and a healthy one (seed 44) were compared at step 2,000, 1,500 steps after the break, with the head re-implemented outside the toolkit, on CPU, with texts of the JaGovFaqs selection set cut to 192 tokens: the losses on 16 questions and 80 documents, the token counts, the attention and the layer swaps on 12 of the documents (1,134 tokens). This is one pair of models: whether the other breaks look the same inside is not known, as only their training logs were kept.

- In the broken model, the feed-forward block of layer 15 (counting from 0) writes a very large value, a median of −5,355, into one dimension of the residual stream, dimension 578, on 1,047 of the 1,134 tokens. The normalisations of the later layers are then dominated by this one dimension: the attention of layers 16 and later becomes nearly uniform, and the final states of all tokens become nearly the same. In the healthy model the same block writes values of a few hundred into that dimension on 28 tokens, separators and punctuation, and leaves the others alone.
- Writing −5,355 into that dimension on every token of the healthy model gives a contrastive loss of 4.381, the logarithm of the 80 candidates, with every text pointing the same way; the broken run's loss reached 100-step window means of up to 3.88 after it broke. A uniform −100 already raises the loss from 0.175 to 4.03: the healthy model is not far from the broken state. The broken model itself, after 1,500 more steps, scores 2.23 on the same texts.
- The value comes mostly from one neuron of that block, 257, whose weights are nearly the same in both models (cosine 0.9999 on the input side). What differs is its input. Swapping layers between the models: the broken model's layers 12 to 24 on the healthy model make the neuron fire on 87% of the tokens, and the broken attention of layers 12 to 15 alone on 55% (the broken feed-forward blocks of those layers alone, on 4%); the healthy model's layers 12 to 24 on the broken model bring the firing back down to 3% of the tokens. No swap changed exactly layers 12 to 14, and the loss of the swapped models was not measured.
- In the healthy model too, about half of the squared norm of a token's final state lies in dimension 578 (median over tokens).

Dimensions that are large on most tokens are known in BERT-type encoders (Kovaleva et al., [BERT Busters](https://arxiv.org/abs/2105.06990); Timkey and van Schijndel, [All bark and no bite](https://arxiv.org/abs/2109.04404)) and can grow during fine-tuning (Rudman et al., [Outlier dimensions encode task-specific knowledge](https://arxiv.org/abs/2310.17715)); very large values on a few tokens, such as separators, are described in decoder language models (Sun et al., [Massive activations in large language models](https://arxiv.org/abs/2402.17762)). Here both meet in one dimension. A spread of the large values to nearly all tokens that ends retrieval training was not found among the reports read here. The comparison shows what one broken model does, not what in training changed its attention. Clipping the value in the broken model to ±100 after training did not bring it back; clipping during training was not tried.
