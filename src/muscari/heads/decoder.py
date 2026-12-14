"""A decoder language model as the encoder of a sparse retriever.

SPLARE (Formal et al., arXiv 2603.13277) puts a frozen, published SAE on the residual stream
of an intermediate layer of a decoder language model, lets every token attend to the whole
text, and trains low-rank adapters for retrieval. ``DecoderTransformer`` is the Sentence
Transformers ``Transformer`` module with the two things that takes: it returns the states of a
chosen layer instead of the final ones, and it can make the attention bidirectional.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from typing import Any

import torch
from sentence_transformers.sparse_encoder.modules import Transformer
from torch import nn


def decoder_blocks(model: nn.Module) -> tuple[nn.Module, str]:
    """The module that holds the list of transformer blocks of ``model`` and the list's name.

    Raises:
        ValueError: if the blocks are not found where the supported architectures keep them.
    """
    candidates = [(model, "layers"), (getattr(model, "model", None), "layers"), (model, "h")]
    # A model with a vision tower keeps its text model apart; an encoder keeps its blocks in "encoder".
    candidates += [(getattr(model, "language_model", None), "layers"), (getattr(model, "encoder", None), "layer")]
    for holder, name in candidates:
        if holder is not None and isinstance(getattr(holder, name, None), nn.ModuleList):
            return holder, name

    raise ValueError(f"Cannot find the transformer blocks of {type(model).__name__}.")


def bidirectional_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The ``(batch, 1, length, length)`` mask that lets every token attend to every attended token.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    It is additive: zero where attention is allowed and the most negative value of ``dtype``
    at padding. Decoders of the ``transformers`` library use a mask of this shape as it is, in
    place of their causal mask.
    """
    visible = attention_mask[:, None, None, :].expand(-1, 1, attention_mask.shape[1], -1).to(dtype)
    return (1.0 - visible) * torch.finfo(dtype).min


class DecoderTransformer(Transformer):
    """``Transformer`` that returns the residual stream after a chosen block, optionally bidirectional.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    Args:
        model_name_or_path: the language model, loaded without its language-model head.
        state_layer: index into the model's ``hidden_states`` of the states to return: ``k`` is
            the output of block ``k - 1`` (counting blocks from 0), before the final
            normalisation. This is the numbering of ``muscari train-sae --layer``; a published
            SAE labelled with a 0-based block index ``n`` needs ``n + 1``. The blocks above are
            removed, in memory and in what is saved. ``None`` returns the final states.
        bidirectional: let every token attend to every token of the text, not only to the ones
            before it. The model was not trained that way, so its states change; SPLARE adapts
            the model to it before retrieval training (masked next-token prediction, as LLM2Vec
            does); ``examples/adapt_bidirectional.py`` is that stage. A block that is not
            attention, such as a linear-recurrence block, stays one-directional whatever the
            mask says.
        kwargs: the arguments of ``Transformer``.

    The mask is passed as a ``(batch, 1, length, length)`` tensor, which decoders of the
    ``transformers`` library use in place of their causal mask.
    """

    config_keys: list[str] = [*Transformer.config_keys, "state_layer", "bidirectional"]

    def __init__(
        self,
        model_name_or_path: str,
        *,
        state_layer: int | None = None,
        bidirectional: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name_or_path, **kwargs)
        self.state_layer = state_layer
        self.bidirectional = bidirectional
        self._captured: torch.Tensor | None = None

        if state_layer is not None:
            self._cut_after(state_layer)

    def _cut_after(self, state_layer: int) -> None:
        """Drop the blocks above ``state_layer`` and capture the output of the last one kept."""
        holder, name = decoder_blocks(self.model)
        blocks = getattr(holder, name)
        if not 1 <= state_layer <= len(blocks):
            raise ValueError(f"state_layer must be between 1 and {len(blocks)}, the number of blocks.")

        setattr(holder, name, blocks[:state_layer])

        # The text model of a multimodal model has a config of its own, inside the whole model's.
        config = getattr(holder, "config", self.model.config)
        config.num_hidden_layers = state_layer
        if isinstance(getattr(config, "layer_types", None), list):
            config.layer_types = config.layer_types[:state_layer]

        getattr(holder, name)[-1].register_forward_hook(self._capture)

    def _capture(self, module: nn.Module, args: Any, output: Any) -> None:
        self._captured = output[0] if isinstance(output, tuple) else output

    def forward(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        if self.bidirectional:
            dtype = next(self.model.parameters()).dtype
            kwargs["attention_mask"] = bidirectional_mask(features["attention_mask"], dtype)

        features = super().forward(features, **kwargs)
        if self.state_layer is not None:
            assert self._captured is not None
            features[self.module_output_name] = self._captured
            self._captured = None
        return features
