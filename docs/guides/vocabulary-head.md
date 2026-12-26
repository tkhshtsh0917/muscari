# Build a retriever on the vocabulary

```python
from muscari.heads import build_vocabulary_encoder

model = build_vocabulary_encoder(
    "sbintuitions/modernbert-ja-30m",
    shift="auto",
    shift_texts=documents_sample,
    fan_out=16,
)
```

`VocabularyPooling` is SPLADE's pooling with the changes of SPARSEUP: a shift subtracted from the logits before the ReLU, estimated here as a quantile of the head's logits on your documents, and a limit on the logits each position keeps. On modernbert-ja-30m, plain SPLADE pooling starts with nearly every dimension active and its training collapsed in this project's runs, as SPARSEUP and Jang et al. report for ModernBERT; with the shift it trains. Entries that differ in case or word-boundary marker can be folded together, and entries such as punctuation can be masked. `rescale_head` divides the head's projection instead (Jang et al.), and `graft_head` puts a head on an encoder that was saved without one.

## Train it

[`examples/train_vocabulary_head.py`](../getting-started/examples.md) is the shortest complete training script, with the shift estimated from the training documents; [Train a retriever](train-retriever.md) covers the losses and every option.
