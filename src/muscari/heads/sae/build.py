"""Put an exported SAE on top of its encoder as a ``SparseEncoder``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import Transformer

from ...sae import ExportedSAE, load_sae
from ..decoder import DecoderTransformer
from ..prompts import registered_prompts
from .pooling import SAEPooling


def _transformer(
    model_name_or_path: str, layer: Any, *, bidirectional: bool, max_seq_length: int | None
) -> Transformer:
    """The encoder module: the model as it is, or a decoder cut after ``layer``."""
    if layer == "last_hidden_state" and not bidirectional:
        return Transformer(model_name_or_path, max_seq_length=max_seq_length)

    return DecoderTransformer(
        model_name_or_path,
        state_layer=None if layer == "last_hidden_state" else int(layer),
        bidirectional=bidirectional,
        max_seq_length=max_seq_length,
    )


def build_sparse_encoder(
    sae: ExportedSAE | str | Path,
    model_name_or_path: str | None = None,
    *,
    prompts: Mapping[str, str | None] | None = None,
    max_seq_length: int | None = None,
    head_kwargs: dict[str, Any] | None = None,
    bidirectional: bool = False,
    **kwargs: Any,
) -> SparseEncoder:
    """Put an exported SAE on top of its encoder as a ``SparseEncoder``, ready to encode or to train.

    An SAE of the final hidden states goes on the model as it is. An SAE of an earlier layer,
    recorded as an index into the model's ``hidden_states``, goes on a ``DecoderTransformer``
    cut after that layer, which is how SPLARE uses a published SAE of a language model.

    Args:
        sae: an exported SAE or its directory.
        model_name_or_path: the encoder; default: the base model recorded with the SAE.
        prompts: the prompts the encoder expects, by name, as ``SparseEncoder`` takes them:
            ``{"query": ..., "document": ...}`` makes ``encode_query`` and ``encode_document``
            use them. Names given no text are left out.
        max_seq_length: truncation length; default: the length the SAE was trained with.
        head_kwargs: arguments for ``SAEPooling``, for example ``{"masked_latents": [...]}``.
        bidirectional: let every token attend to the whole text; for decoder language models.
        kwargs: passed on to ``SparseEncoder``.

    Raises:
        ValueError: if no encoder is given and none is recorded, or if the layer the SAE was
            trained on is neither ``last_hidden_state`` nor a positive index.
    """
    if not isinstance(sae, ExportedSAE):
        sae = load_sae(sae)

    layer = sae.config.get("layer", "last_hidden_state")
    if layer != "last_hidden_state" and not (str(layer).isdigit() and int(layer) > 0):
        raise ValueError(
            f"A retrieval head needs an SAE of last_hidden_state or of a layer index above 0, not {layer!r}."
        )

    model_name_or_path = model_name_or_path or sae.config.get("base_model")
    if model_name_or_path is None:
        raise ValueError("model_name_or_path is required: the SAE config records no base model.")

    transformer = _transformer(
        model_name_or_path,
        layer,
        bidirectional=bidirectional,
        max_seq_length=max_seq_length or sae.config.get("max_seq_length"),
    )
    head = SAEPooling.from_sae(sae, **(head_kwargs or {}))

    return SparseEncoder(
        modules=[transformer, head],
        prompts=registered_prompts(prompts),
        similarity_fn_name="dot",
        **kwargs,
    )
