# Runs that diverged

Some runs of the retrieval example break partway through: the contrastive loss jumps, the texts come to share a few dimensions, and the evaluation after training ends far below the other seeds. This page counts how often that happened in this project's runs, how the rule of the [divergence guard](../guides/train-retriever.md#a-run-that-diverges) was chosen, and what a broken model does inside. What sets a break off during training is not known.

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

## Runs since the rule was chosen

Seven more runs of the SAE head of ruri-v3-pt-310m with the contrastive loss alone, at 512 tokens, each logged at every step:

- Four runs of 2,000 steps (seeds 42 to 45) in which the masked latents were also kept out of each token's top-k selection, to test whether they draw a break in. Seed 43 broke (the window ending at step 500 rose to 0.642 from a lowest 0.233, and the next one was above 1.0) and the others did not; G3 raised its alarm at step 500 in the broken run and none in the others. The selection without the masked latents did not prevent the break, and the three runs that did not break were level with the references of the [variants](variants.md) on its two selection sets: their means were within 0.004 of each other.
- Three runs of seed 43, the seed of three of the breaks so far, stopped at step 600 by plan. None broke and G3 raised no alarm.

## Inside a broken run

The broken run of the four above (seed 43) and a healthy one (seed 44) were compared at step 2,000, on the hidden states of their encoders:

- In the broken model, the feed-forward block of layer 15 (counting from 0) writes a very large value, a median of −5,355, into one dimension of the residual stream, dimension 578, on about 92% of the tokens. The final layer normalisation then divides every token's state by a norm that this one dimension dominates, and the states of all tokens become nearly the same. In the healthy model the same block writes values of a few hundred into that dimension on about 2% of the tokens, the separators and punctuation, and leaves the others alone.
- Writing −5,355 into that dimension on every token of the healthy model gives the broken run's figures: a contrastive loss of 4.381, the logarithm of the 80 candidates in a batch, and every text pointing the same way. A uniform −100 already raises the loss from 0.175 to 4.03: the healthy model is not far from the broken state.
- The value comes from one neuron of that block, 257, whose weights are the same in both models (cosine 0.9999). What differs is its input: swapping layers between the models, the broken model's layers 12 to 14, mainly their attention, make the healthy model's neuron fire on all tokens, and the healthy model's layers 12 to 15 bring the broken model back.
- In the healthy model too, about half of the squared norm of a token's final state lies in dimension 578 (median over tokens).

Large activations in a few residual dimensions have been described in decoder language models, among them by Sun et al. ([Massive activations in large language models](https://arxiv.org/abs/2402.17762)); a spread to all tokens that ends retrieval training was not found among the reports read here. The comparison is of two models 1,500 steps after the break and shows what a broken model does, not what in training changed its attention. Clipping the value in the broken model after training did not bring it back; clipping during training was not tried.
