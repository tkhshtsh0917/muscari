# Licensing and third-party references

muscari

Copyright 2026 The muscari contributors.

muscari is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the terms. This notice provides attribution and does not modify the license.

PyTorch, Transformers, Datasets, safetensors and the optional SAELens backend are installed as separate dependencies. They retain their own licenses and notices; their source distributions are not bundled in muscari's wheel or source archive.

The Top-K sparse autoencoder follows Gao et al., "Scaling and evaluating sparse autoencoders". The [reference implementation](https://github.com/openai/sparse_autoencoder/tree/4965b941e9eb590b00b253a2c406db1e1b193942) (MIT License) was read to check details; none of its code is bundled in muscari. The `topk` trainer follows the recipe described on the model card of [mahiyama/modernbert-ja-310m-sae](https://huggingface.co/mahiyama/modernbert-ja-310m-sae); the training code of those models is not public, and muscari is an independent implementation that is not affiliated with their author. The research references are listed in the [design guide](https://github.com/tkhshtsh0917/muscari/blob/main/docs/design.md#research-background). Preserve applicable upstream licenses, notices and attribution when redistributing third-party material.

Models and datasets named in the documentation, such as ruri-v3 and its fine-tuning dataset, are not distributed with muscari. Check their licenses before using them or publishing an SAE trained on them.
