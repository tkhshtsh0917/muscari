# Decoder language models

!!! warning "Experimental"
    The decoder head is outside the interface promised to stay stable from 1.0 and may change in a minor release: `DecoderTransformer`, an inner layer of a decoder chosen with `--layer`, `--bidirectional`, `--lora-*`, `import-sae --layout qwen-scope`, the `llm` extra and `examples/adapt_bidirectional.py`. `--layer` itself, which picks the hidden states of any encoder, is stable.

For a decoder language model with a published SAE of an inner layer (SPLARE): `muscari import-sae --layout qwen-scope --layer N` brings in the SAE, `--bidirectional` lets every token attend to the whole text, and `--lora-rank` trains low-rank adapters instead of the model's weights (needs `peft`, the `llm` extra). The model is cut after the SAE's layer (`muscari.heads.DecoderTransformer`). `examples/adapt_bidirectional.py` adapts a decoder model to bidirectional attention beforehand, with masked next-token prediction as in LLM2Vec, and saves a model to start from.


The [SPLARE recipe](recipes.md#splare) shows the commands in order. These parts have run on randomly initialised models only.
