# The SAE this project publishes

[tkhshtsh0917/modernbert-ja-310m-sae-65k](https://huggingface.co/tkhshtsh0917/modernbert-ja-310m-sae-65k) is a Top-K SAE on the last hidden states of [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m): 65,536 latents, `k = 16`, one billion tokens. It is the only run of this project at the size of its reference, the [SAE used by Shizuku](https://huggingface.co/mahiyama/modernbert-ja-310m-sae), and it was made to check that the toolkit gets from a corpus to an SAE of that quality end to end. The examples in this documentation load it.

It was trained and measured before the package was reorganised for 0.1.0, with the option and key names of that time. The weights are unchanged; the keys of `sae_config.json` and `metrics.json` were renamed to the ones 0.1.0 writes.

## Training

| | |
| --- | --- |
| Encoder | sbintuitions/modernbert-ja-310m, last hidden state (768 dimensions), bfloat16 autocast |
| SAE | 65,536 latents, Top-K with `k = 16`, float32 |
| Inputs | content tokens only, no prompt, texts cut at 1,024 tokens |
| Tokens | 999,997,440: 735,557,255 of documents and 264,791,148 of queries |
| Hardware | one NVIDIA RTX 4090, 6.6 hours, about 42,000 tokens per second |

```text
muscari train-sae --trainer topk
  --model sbintuitions/modernbert-ja-310m --max-seq-length 1024
  --num-latents 65536 --k 16 --batch-tokens 8192
  --lr 5e-4 --warmup-frac 0.05 --aux-k 256 --aux-coef 0.03125
  --dead-after-tokens 10000000 --total-tokens 1000000000 --holdout-pct 5 --seed 42
  --encoder-amp --text-batch-size 64
```

The corpus has 8,953,217 rows of queries and documents from public datasets: web FAQ pairs ([mahiyama/mqa-ja](https://huggingface.co/datasets/mahiyama/mqa-ja)), Wikipedia question-answer pairs ([mahiyama/auto-wiki-qa](https://huggingface.co/datasets/mahiyama/auto-wiki-qa)), Japanese Wikipedia articles and passages, and questions of several question-answering datasets from [hpprc/emb](https://huggingface.co/datasets/hpprc/emb). It contains no data derived from MS MARCO and none released for non-commercial use only. Rows whose question equals a question of JQaRA after NFKC normalisation were dropped, because JQaRA evaluates the retrieval models below. The model card lists every part with its size and license. Training read the corpus as a shuffled stream and had started its second pass when it reached one billion tokens; 5% of the rows were held out.

## Reconstruction

On 2 million tokens each, against the published SAE of the same encoder and size:

| Texts | SAE | FVU | Masked-LM loss recovered (100 texts) | Latents never active |
| --- | --- | ---: | ---: | ---: |
| [JaGovFaqs-22k](https://huggingface.co/datasets/matsuxr/JaGovFaqs-22k), seen by neither SAE | this project's | 0.2253 | 0.9152 | 6.6% |
| | published | 0.2144 | 0.9077 | 5.6% |
| The 5% held out from this project's corpus | this project's | 0.1526 | 0.9360 | 0.05% |
| | published | 0.1543 | 0.9322 | 0.1% |

The held-out texts come from sources the published SAE was also trained on, so it may have seen some of them. Running the encoder in float32 instead of bfloat16 changed these values by at most 0.0001. On the held-out tokens about a quarter of the latents fired less than a tenth as often as the average latent.

## Retrieval

Each SAE as a frozen head on modernbert-ja-310m, with the encoder trained for 2,000 steps of 16 queries on the retrieval subsets of [cl-nagoya/ruri-v3-dataset-ft](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-ft) without `jqara`. nDCG@10 on 800 test queries of JQaRA with 100 candidates each, for seeds 42, 43 and 44:

| Head | nDCG@10 | Vectors capped at 64 / 256 weights | Non-zero weights, query / document | FLOPS |
| --- | --- | --- | --- | --- |
| This project's SAE | 0.640 / 0.643 / 0.637 | 0.638 / 0.647 / 0.633 | about 117 / 245 | 5.9 to 6.4 |
| Published SAE | 0.635 / 0.641 / 0.636 | 0.637 / 0.643 / 0.637 | about 115 / 233 | 5.4 to 6.2 |
| Vocabulary head (logit shift, 16 logits per position) | 0.640 / 0.645 / 0.643 | 0.614 / 0.630 / 0.617 | about 102 / 470 | 6.1 to 6.6 |

Over the three seeds, this project's SAE minus the published one is +0.003 without a cap (95% interval over queries -0.002 to +0.008) and -0.000 with the cap (-0.006 to +0.006).

- **The two SAEs are equivalent in these measurements.** The pipeline, from a corpus built here to a frozen retrieval head, gives what the published SAE gives.
- **The retrieval training is short and small.** These are not results of a finished retriever, and one benchmark was used.
- **Not looked at.** No other layer or encoder, no domain far from web FAQs and Wikipedia, and the latents were not labelled or inspected one by one.
