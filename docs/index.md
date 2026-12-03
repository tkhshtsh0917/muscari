---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# muscari

Parts for building learned sparse retrieval models with [Sentence Transformers](https://sbert.net/),
and for training the sparse autoencoders (SAEs) that some of them use as their vocabulary.

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[New to sparse retrieval?](concepts/sparse-retrieval.md){ .md-button }
[Examples](getting-started/examples.md){ .md-button }
[API reference](reference/api/index.md){ .md-button }

</div>

A learned sparse retriever turns a text into a vector with a few hundred non-zero weights, so that an inverted index can search it. SPLADE reads those weights off the language-model head, one dimension per vocabulary entry. Newer models take the latents of an SAE instead (SAE-SPLADE, SPLARE, SlideOn), or change how the head's logits become weights (SPARSEUP). muscari adds what these models need as modules, losses and callbacks that plug into Sentence Transformers' `SparseEncoder` and `SparseEncoderTrainer`. It is a toolkit: every choice the sources disagree on is an option.

If you know dense embedding models and have not used a sparse one, start with [What is learned sparse retrieval?](concepts/sparse-retrieval.md). [Coming from dense models](concepts/from-dense.md) maps what you know onto sparse training, and [Methods at a glance](concepts/methods.md) puts the supported methods side by side, with what speaks for each and what it costs. With a task or a problem in mind, start from [What do you want to do?](getting-started/find-your-way.md)

<div class="grid cards" markdown>

-   :material-memory:{ .lg .middle } **Train an SAE on an encoder**

    ---

    Top-K SAEs on the token states of any Hugging Face encoder: streamed activations, content tokens only, a sparse backward pass, two trainers and one file format.

    [:octicons-arrow-right-24: Train an SAE](guides/train-sae.md)

-   :material-magnify-scan:{ .lg .middle } **See what an SAE learned**

    ---

    Reconstruction and dictionary use, what each latent fires on, and how the encoder ranks with the SAE in its path, before any retrieval training.

    [:octicons-arrow-right-24: Evaluate and inspect](guides/evaluate-sae.md)

-   :material-vector-combine:{ .lg .middle } **SAE latents as the vocabulary**

    ---

    `SAEPooling` puts an SAE on its encoder as the head of a sparse encoder: frozen or trained, with its own `k`, a gate per latent, a load-balance term.

    [:octicons-arrow-right-24: Build a retriever on an SAE](guides/sae-head.md)

-   :material-format-letter-case:{ .lg .middle } **A sparser SPLADE head**

    ---

    `VocabularyPooling` shifts the logits, limits them per position, folds spellings and masks noise entries, so that ModernBERT-style encoders train.

    [:octicons-arrow-right-24: Build a retriever on the vocabulary](guides/vocabulary-head.md)

-   :material-school:{ .lg .middle } **Losses, schedules, recipes**

    ---

    Contrastive, KL, MarginMSE and soft-label terms on one scale, training under caps, and nine option files with the published settings of seven methods.

    [:octicons-arrow-right-24: Train a retriever](guides/train-retriever.md)

-   :material-speedometer:{ .lg .middle } **A smaller encoder for queries**

    ---

    Documents through a large encoder, queries through a small one, in one model; for SAE heads the query side starts from a map between the two encoders.

    [:octicons-arrow-right-24: Separate encoders](guides/query-encoder.md)

-   :material-chart-box:{ .lg .middle } **Evaluate under caps**

    ---

    Reranking and retrieval at several limits on the vector size, with size and FLOPS, and intervals over runs and queries when two models are compared.

    [:octicons-arrow-right-24: Evaluate a retriever](guides/evaluate-retriever.md)

-   :material-flask:{ .lg .middle } **What has been measured**

    ---

    Small runs on Japanese encoders, with their conditions and limits. A recipe copies a source's settings; it does not promise the source's results.

    [:octicons-arrow-right-24: Measurements](measurements/index.md)

</div>

## Two things this project does not claim

A recipe copies what a paper, a model card or released code states and marks every value that is this project's own; a reimplementation from a description is not a reproduction. And published values do not carry over between encoders: in the recipes here, FLOPS weights range from 2e-5 to 0.06, contrastive temperatures from 0.02 to 6, and distillation temperatures from 1 to 80. That is why the [diagnostics](guides/train-retriever.md#read-the-start-before-training) exist: they measure, before training, the quantities those settings act on.

The interfaces still move while the major version is 0; the [changelog](about/changelog.md) says how versions are numbered, and [What is verified](design/verification.md) lists what has run where.
