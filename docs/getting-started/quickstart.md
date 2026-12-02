# Quickstart

Four short steps: search with a published SAE, train an SAE of your own, train a retriever on it, and evaluate the result. Each links to the guide with the details.

```bash
pip install "muscari[retrieval] @ git+https://github.com/tkhshtsh0917/muscari.git"
```

## 1. Search with an SAE, nothing trained

An SAE on its encoder is already a sparse encoder. `build_sparse_encoder` takes a directory or a Hugging Face Hub repository of an exported SAE and returns a Sentence Transformers `SparseEncoder`:

```python
from muscari.heads import build_sparse_encoder

model = build_sparse_encoder("tkhshtsh0917/modernbert-ja-310m-sae-65k")

queries = model.encode_query(["名古屋の名物料理は？"])
documents = model.encode_document(
    [
        "味噌カツは名古屋の名物で、豚カツに八丁味噌のたれをかけて食べる。",
        "富士山は静岡県と山梨県にまたがる日本一高い山である。",
    ]
)
print(model.similarity(queries, documents))
```

Each vector has one dimension per latent of the SAE, 65,536 here, and a few hundred of them are non-zero. To look inside the SAE itself, token by token:

```python
from muscari import EncoderActivationSource, load_sae

sae = load_sae("tkhshtsh0917/modernbert-ja-310m-sae-65k")
source = EncoderActivationSource.from_pretrained(sae.config["base_model"])

states = source.encode_batch(["名古屋の名物料理は？"])  # (content tokens, d_in)
# (content tokens, latents), k non-zero per token
features = sae.encode(states.to(sae.encoder_weight.device))
```

More: [Build a retriever on an SAE](../guides/sae-head.md), [Evaluate and inspect an SAE](../guides/evaluate-sae.md).

## 2. Train an SAE

`muscari train-sae` streams texts through a frozen encoder and trains a Top-K SAE on the states of the content tokens. A small first run:

```bash
muscari train-sae \
  --trainer topk \
  --model cl-nagoya/ruri-v3-30m \
  --dataset cl-nagoya/ruri-v3-dataset-ft \
  --subsets jsquad \
  --columns "anc=検索クエリ: " "pos=検索文書: " "neg=検索文書: " \
  --num-latents 8192 \
  --total-tokens 5000000 \
  --dead-after-tokens 1000000 \
  --out runs/sae
```

`--columns` lists the dataset columns to read and the prompt the encoder expects for each. The run writes `sae.safetensors`, `sae_config.json` and the held-out evaluation in `metrics.json`. The defaults without the three size options are 65,536 latents and one billion tokens.

More: [Train an SAE](../guides/train-sae.md), [Files a run writes](../reference/files.md).

## 3. Train a retriever

The shortest training script puts the SAE on its encoder and trains with Sentence Transformers' trainer:

```bash
python examples/train_sae_head.py --sae runs/sae \
  --query-prompt "検索クエリ: " --document-prompt "検索文書: " \
  --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \
  --query-column anc --positive-column pos \
  --max-steps 1000 --out runs/retriever
```

`examples/train_vocabulary_head.py` does the same with a SPLADE-style head on the language model, and `examples/train_retriever` is the script with every option: hard negatives, distillation, caps and the published recipes.

More: [Train a retriever](../guides/train-retriever.md), [Examples](examples.md).

## 4. Use and evaluate it

```python
from muscari.evaluation.models import load_model

model = load_model("runs/retriever/model")
queries = model.encode_query(["名古屋の名物料理は？"])
documents = model.encode_document(["味噌カツは名古屋の名物です。"])
scores = model.similarity(queries, documents)
```

```bash
muscari eval-retriever --model runs/retriever/model \
  --benchmark jqara --caps full 64/256 --out runs/retriever/eval.json
```

More: [Evaluate a retriever](../guides/evaluate-retriever.md).
