# Acknowledgements and background

- Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093): Top-K SAEs, AuxK, the initialisation. Their [reference implementation](https://github.com/openai/sparse_autoencoder) was read to check details and motivated the sparse backward pass.
- mahiyama's [Shizuku](https://huggingface.co/mahiyama/sae-splade-ja-310m) models and the [SAE model card](https://huggingface.co/mahiyama/modernbert-ja-310m-sae) whose recipe the `topk` trainer follows.
- [From Tokens to Concepts: Leveraging SAE for SPLADE](https://arxiv.org/abs/2604.21511) (SAE-SPLADE, with its [code](https://github.com/yzong12138/sae_splade)), [Learning Retrieval Models with Sparse Autoencoders](https://arxiv.org/abs/2603.13277) (SPLARE) and LightOn's [SlideOn](https://github.com/lightonai/slideon-mslideon) for the SAE heads.
- [SPARSEUP](https://arxiv.org/abs/2611.09680) and [Rescaling MLM-Head for Neural Sparse Retrieval](https://arxiv.org/abs/2606.18811) for the vocabulary head; [YAST](https://github.com/hotchpotch/yast) and the model cards of the Shizuku models for the Japanese recipes; [Qwen-Scope](https://arxiv.org/abs/2605.11887) for published SAEs of language models.
- [Sentence Transformers](https://sbert.net/), whose sparse encoder everything here plugs into.
- [SAELens](https://pypi.org/project/sae-lens/) for the second training backend.
- [ruri-v3](https://huggingface.co/cl-nagoya/ruri-v3-310m) and its [fine-tuning dataset](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-ft), used as the running example.

## Research background

- Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093), 2024. Top-K SAEs, AuxK, dead latents, initialisation.
- Bussmann et al., [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410), 2024. The `batchtopk` architecture of the SAELens backend.
- Formal et al., [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/abs/2107.05720), 2021. The retrieval model family whose vocabulary an SAE replaces.
- [From Tokens to Concepts: Leveraging SAE for SPLADE](https://arxiv.org/abs/2604.21511) (SAE-SPLADE). Replaces the masked-language-model head of SPLADE with an SAE on an encoder.
- [Learning Retrieval Models with Sparse Autoencoders](https://arxiv.org/abs/2603.13277) (SPLARE). Sparse retrieval with a frozen SAE on an LLM backbone.
- mahiyama, [modernbert-ja-310m-sae](https://huggingface.co/mahiyama/modernbert-ja-310m-sae) and [sae-splade-ja-310m](https://huggingface.co/mahiyama/sae-splade-ja-310m) (Shizuku). The recipe followed by the `topk` trainer.
- [SAELens](https://pypi.org/project/sae-lens/). The second training backend.
