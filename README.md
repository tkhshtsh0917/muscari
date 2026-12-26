<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tkhshtsh0917/muscari/main/assets/wordmark-dark.svg">
    <img alt="muscari" src="https://raw.githubusercontent.com/tkhshtsh0917/muscari/main/assets/wordmark.svg">
  </picture>
</h1>

**Learned sparse retrieval, built on Sentence Transformers.**

[![checks](https://github.com/tkhshtsh0917/muscari/actions/workflows/ci.yml/badge.svg)](https://github.com/tkhshtsh0917/muscari/actions/workflows/ci.yml)
[![docs](https://img.shields.io/badge/docs-tkhshtsh0917.github.io%2Fmuscari-4a45b8)](https://tkhshtsh0917.github.io/muscari/)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Parts for building learned sparse retrieval models with [Sentence Transformers](https://sbert.net/), and for training the sparse autoencoders (SAEs) that some of them use as their vocabulary.

SPLADE reads a text's sparse vector off the language-model head, one dimension per vocabulary entry. Newer models take the latents of an SAE instead (SAE-SPLADE, SPLARE, SlideOn) or change how the head's logits become weights (SPARSEUP). muscari adds what these models need as modules, losses and callbacks that plug into `SparseEncoder` and `SparseEncoderTrainer`. It is a toolkit: every choice the sources disagree on is an option.

**Documentation: <https://tkhshtsh0917.github.io/muscari/>**

New to sparse retrieval? [What is learned sparse retrieval?](https://tkhshtsh0917.github.io/muscari/concepts/sparse-retrieval/) explains it for users of dense models, and [Methods at a glance](https://tkhshtsh0917.github.io/muscari/concepts/methods/) compares the methods muscari has parts for.

## Install

```bash
pip install "muscari[retrieval]"
```

Python 3.11 or later. Without `[retrieval]` you get SAE training and analysis only; `[saelens]` adds a second training backend and `[llm]` adapters for decoder language models; both are experimental.

## Usage

### Search with a published retriever

[muscari-ja-310m-sae](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-sae) is a Japanese retriever trained with muscari. It loads without `trust_remote_code`; the model cards name the release to install.

```python
from muscari.evaluation.models import load_model

model = load_model("tkhshtsh0917/muscari-ja-310m-sae")

documents = [
    "味噌カツは名古屋の名物で、豚カツに八丁味噌のたれをかけて食べる。",
    "富士山は静岡県と山梨県にまたがる日本一高い山である。",
    "ひつまぶしは名古屋のうなぎ料理で、三通りの食べ方で楽しむ。",
]
queries = model.encode_query(["名古屋の名物料理は？"], max_active_dims=64)
vectors = model.encode_document(documents, max_active_dims=256)
scores = model.similarity(queries, vectors)[0]
for score, text in sorted(zip(scores.tolist(), documents), reverse=True):
    print(f"{score:6.2f}  {text}")
```

```text
 61.60  味噌カツは名古屋の名物で、豚カツに八丁味噌のたれをかけて食べる。
 51.94  ひつまぶしは名古屋のうなぎ料理で、三通りの食べ方で楽しむ。
  1.35  富士山は静岡県と山梨県にまたがる日本一高い山である。
```

`max_active_dims` keeps the 64 largest weights of a query and the 256 largest of a document. With these caps the SAE model's nDCG@10 moved by 0.005 or less on the test sets, while the vocabulary model lost up to 0.054: see [the measurements](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/#test-sets). [Use with a search engine](https://tkhshtsh0917.github.io/muscari/guides/search-engine/) puts the vectors in an index.

### Search with an SAE, nothing trained

An exported SAE on its encoder is already a `SparseEncoder`, before any retrieval training. The SAE comes from a directory or a Hugging Face Hub repository:

```python
from muscari.heads import build_sparse_encoder

model = build_sparse_encoder("tkhshtsh0917/modernbert-ja-310m-sae-65k")

queries = model.encode_query(["名古屋の名物料理は？"])
documents = model.encode_document(["味噌カツは名古屋の名物です。", "富士山は日本一高い山です。"])
print(model.similarity(queries, documents))
```

### Look inside an SAE

```python
from muscari import EncoderActivationSource, load_sae, shared_latents

sae = load_sae("tkhshtsh0917/modernbert-ja-310m-sae-65k")
source = EncoderActivationSource.from_pretrained(sae.config["base_model"])

states = source.encode_batch(["日本で一番高い山はどこ？"])  # (content tokens, d_in)
features = sae.encode(states.to(sae.encoder_weight.device))  # k non-zero per token

# Why do two texts match? The latents they share, and the token of each text behind them.
pair = ("日本で一番高い山はどこ？", "富士山は日本一高い山です。")
for entry in shared_latents(source, sae, *pair, top=6):
    tokens = f"{entry.query_token} ↔ {entry.document_token}"
    print(f"{entry.latent:>6} {entry.weight:5.2f}  {tokens}")
```

```text
 43688  8.58  ？ ↔ 。
 12710  5.52  山 ↔ 山
   475  3.97  山 ↔ 山
 24623  3.81  一番高い ↔ 高い
 20339  3.80  一番高い ↔ 高い
 40825  3.25  日本で ↔ 日本一
```

A latent has no name, so this is how a score over latents is read. 一番高い and 高い, and 日本で and 日本一, are different tokens joined by a latent, which an index of exact terms cannot do. Latent 43688 is strongest on the last token of every text tried, so it adds about the same to every score: a candidate for `masked_latents`. More under [Evaluate and inspect an SAE](https://tkhshtsh0917.github.io/muscari/guides/evaluate-sae/#why-two-texts-match).

```bash
muscari inspect-sae --sae tkhshtsh0917/modernbert-ja-310m-sae-65k \
  --data-files texts.jsonl --columns text    # what each latent fires on
```

### Train an SAE on your encoder

The commands use a small Japanese encoder and its dataset. muscari is not tied to either: [what to change for yours](https://tkhshtsh0917.github.io/muscari/getting-started/your-encoder/).

```bash
muscari train-sae --trainer topk \
  --model cl-nagoya/ruri-v3-30m \
  --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \
  --columns "anc=検索クエリ: " "pos=検索文書: " "neg=検索文書: " \
  --num-latents 8192 --total-tokens 5000000 --dead-after-tokens 1000000 \
  --out-dir runs/sae
```

`--columns` names the dataset columns and the prompt the encoder expects for each. Activations are streamed, only content tokens are learned, and the result is `sae.safetensors` with `sae_config.json`.

### Train a retriever

```bash
# SAE latents as the vocabulary
python examples/train_sae_head.py --sae runs/sae \
  --query-prompt "検索クエリ: " --document-prompt "検索文書: " \
  --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \
  --query-column anc --positive-column pos --out-dir runs/retriever

# or the language-model head, with SPARSEUP's shift and fan-out
python examples/train_vocabulary_head.py --model sbintuitions/modernbert-ja-30m \
  --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \
  --query-column anc --positive-column pos --out-dir runs/retriever
```

In Python the heads are `muscari.heads.build_sparse_encoder` and `build_vocabulary_encoder`, and the losses of `muscari.training.losses` wrap Sentence Transformers' `SpladeLoss`. `examples/train_retriever` is the script with every option, with [recipes](https://tkhshtsh0917.github.io/muscari/guides/recipes/) that copy the published settings of seven methods.

### Use and evaluate it

```python
from muscari.evaluation.models import load_model

model = load_model("runs/retriever/model")
queries = model.encode_query(["名古屋の名物料理は？"])
documents = model.encode_document(["味噌カツは名古屋の名物です。"])
scores = model.similarity(queries, documents)
```

```bash
muscari eval-retriever --model runs/retriever/model --benchmark jqara \
  --caps full 64/256 --out runs/retriever/eval.json
```

## What is in it

| Part | Where |
| --- | --- |
| SAE training on encoder token states, two trainers, one file format | `muscari train-sae`, `muscari.sae` |
| SAE evaluation: reconstruction, per text, per latent, reranking with nothing trained | `muscari eval-sae`, `inspect-sae`, `probe-sae`, `muscari.analysis` |
| SAE head and vocabulary head for `SparseEncoder` | `muscari.heads` |
| A smaller encoder for queries than for documents | `muscari.heads.combine_encoders`, `build_asymmetric_sae_encoder` |
| Losses, schedules, training under caps | `muscari.training` |
| Evaluation at several vector sizes, comparison of runs, diagnostics | `muscari eval-retriever`, `compare-runs`, `muscari.evaluation` |
| Published SAEs and decoder language models (experimental) | `muscari import-sae`, `muscari.heads.DecoderTransformer` |
| Runnable examples and recipes | [`examples/`](examples/README.md) |

## Status

Version `1.2.0`. From 1.0 the version number says what an upgrade can break, and the experimental parts are outside that promise: [What stays stable from 1.0](https://tkhshtsh0917.github.io/muscari/getting-started/upgrade/#what-stays-stable-from-10). A recipe copies what its source states and does not promise the source's results. Three SAEs have been trained on one billion tokens each, two with 65,536 latents and one with 131,072, and the two with 65,536 are published; apart from the two published retrievers, the muscari-ja models, the retrieval training measured so far is small, and some parts have run on randomly initialised models only: see [Measurements](https://tkhshtsh0917.github.io/muscari/measurements/) and [What is verified](https://tkhshtsh0917.github.io/muscari/design/verification/).

## Acknowledgements

muscari builds on [Sentence Transformers](https://sbert.net/) and follows Gao et al. (Top-K SAEs), SAE-SPLADE, SPLARE, SlideOn, SPARSEUP, the Shizuku models and YAST. The [full list](https://tkhshtsh0917.github.io/muscari/about/acknowledgements/) names what each part takes from where.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
