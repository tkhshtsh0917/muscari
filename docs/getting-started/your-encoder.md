# Use your own encoder

muscari is not tied to an encoder or to a language. The commands in these pages use small Japanese encoders and a Japanese dataset, because those are what this project trained and measured with. This page lists what to change for yours.

## What the encoder needs

| Part | Needs |
| --- | --- |
| Training an SAE, the SAE head | an encoder that Transformers loads with `AutoModel`; no language-model head |
| The vocabulary head | the masked-language-model head the encoder was pre-trained with. One that was saved without it can take the head of another checkpoint with the same architecture and vocabulary: [`muscari graft-head`](../reference/cli.md) |
| A second encoder for queries | the tokenizer of the document encoder |

A decoder language model can serve as the encoder too, as an [experimental part](../guides/decoder-models.md).

## What to change in the commands

| In these pages | What it is | For yours |
| --- | --- | --- |
| `cl-nagoya/ruri-v3-30m`, `sbintuitions/modernbert-ja-30m` | the encoder: a dense retriever, and a masked language model that has its head | the Hub id or the directory of your encoder |
| `検索クエリ: `, `検索文書: ` | the texts that encoder expects in front of a query and of a document | the ones its model card names, spaces included, for example `query: ` and `passage: `; none for an encoder without them |
| `cl-nagoya/ruri-v3-dataset-ft` with `jsquad` | a dataset with a query in `anc`, a relevant text in `pos` and irrelevant ones in `neg` | a dataset on the Hub, or your own files with `--data-files` |
| `--benchmark jqara` | a Japanese reranking benchmark | `--data-files` with one candidate per row, or `--retrieval` with a collection in the MTEB layout |

The same two steps with an encoder that expects `query: ` and `passage: `, on files of your own:

```bash
muscari train-sae --trainer topk --model your/encoder \
  --data-files pairs.jsonl --columns "query=query: " "positive=passage: " \
  --num-latents 8192 --total-tokens 5000000 --dead-after-tokens 1000000 \
  --out-dir runs/sae

python examples/train_sae_head.py --sae runs/sae \
  --query-prompt "query: " --document-prompt "passage: " \
  --data-files pairs.jsonl --query-column query --positive-column positive \
  --max-steps 1000 --out-dir runs/retriever
```

- An SAE records its encoder by the id on the Hub. For an encoder in a local directory it records the last part of the path only, so give `--model` in the second command too.
- An encoder without prompts takes labels instead, so that queries and documents are still reported apart: `--columns "query:query=" "positive:document="`, and no prompt options in the second command.

## What does not carry over

- **The settings of the loss.** The size of the logits and of the activations differs between encoders, and with it the shift, the scale of the contrastive loss, the weight of the regulariser and the temperatures. [`--diagnose`](../guides/train-retriever.md#read-the-start-before-training) measures, before training, the quantities they act on.
- **Folding spellings.** `--fold-vocabulary` merges entries that differ in case or in the mark for the start of a word. It matters for a language with both, and does nothing for Japanese.
- **The measured numbers.** Everything under [Measurements](../measurements/index.md) was run with Japanese encoders and texts. The automated tests use small models with random weights, so for another language nothing has been measured here.
