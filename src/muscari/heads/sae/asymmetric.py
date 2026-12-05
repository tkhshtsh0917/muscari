"""An SAE-based ``SparseEncoder`` with a smaller encoder for queries than for documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import Transformer

from ...encoding import EncoderActivationSource
from ...sae import ExportedSAE, load_sae
from ..prompts import registered_prompts
from ..routes import combine_encoders
from .build import build_sparse_encoder
from .stitching import fit_state_map, stitched_query_head


def _sources(
    query_model: str,
    document_model: str,
    *,
    max_seq_length: int,
    text_batch_size: int,
    device: str,
) -> tuple[EncoderActivationSource, EncoderActivationSource]:
    """Activation sources of the two encoders with the same settings, for fitting the map."""
    settings: dict[str, Any] = {
        "max_seq_length": max_seq_length,
        "text_batch_size": text_batch_size,
        "device": device,
    }
    small = EncoderActivationSource.from_pretrained(query_model, **settings)
    large = EncoderActivationSource.from_pretrained(document_model, **settings)

    return small, large


def build_asymmetric_sae_encoder(
    sae: ExportedSAE | str | Path,
    query_model_name_or_path: str,
    texts: Sequence[str],
    model_name_or_path: str | None = None,
    *,
    prompts: Mapping[str, str | None] | None = None,
    max_seq_length: int | None = None,
    head_kwargs: dict[str, Any] | None = None,
    ridge: float = 1e-3,
    text_batch_size: int = 32,
    device: str | None = None,
) -> SparseEncoder:
    """Documents through the SAE's own encoder, queries through a smaller one with a stitched head.

    The document side is ``build_sparse_encoder(sae, model_name_or_path)``. The query side is
    ``query_model_name_or_path`` with a trainable ``SAEPooling`` that starts as the SAE composed
    with a linear map from the small encoder's states to the large one's
    (``muscari.heads.sae.stitching``), fitted on ``texts`` encoded as queries. Both encoders
    must use the same tokenizer. Train the result before using it: the map is only a start.

    Args:
        sae: an exported SAE of ``last_hidden_state``, or its directory or Hub repository.
        query_model_name_or_path: the encoder for queries.
        texts: queries to fit the map on; a few hundred are enough for a start.
        model_name_or_path: the encoder for documents; default: the base model the SAE records.
        prompts: the prompts the two encoders expect, ``{"query": ..., "document": ...}``; the
            query prompt is also put in front of ``texts`` for the fit.
        max_seq_length: truncation length; default: the length the SAE was trained with.
        head_kwargs: arguments for both heads other than ``trainable`` and ``k``, for example
            ``{"saturation": "none"}``.
        ridge: strength of the penalty of the fit.
        text_batch_size: texts per forward pass during the fit.
        device: device of the model.

    Raises:
        ValueError: if the SAE is not of ``last_hidden_state``, records no base model while none
            is given, or the two encoders tokenize differently.
    """
    if not isinstance(sae, ExportedSAE):
        sae = load_sae(sae)
    if sae.config.get("layer", "last_hidden_state") != "last_hidden_state":
        raise ValueError("A stitched query head needs an SAE of last_hidden_state.")

    length = max_seq_length or sae.config.get("max_seq_length")
    query_prompt = (prompts or {}).get("query") or ""
    shared = dict(head_kwargs or {})
    document = build_sparse_encoder(
        sae,
        model_name_or_path,
        prompts={"document": (prompts or {}).get("document")},
        max_seq_length=length,
        head_kwargs=shared,
        device=device,
    )

    small, large = _sources(
        query_model_name_or_path,
        model_name_or_path or sae.config["base_model"],
        max_seq_length=length or 512,
        text_batch_size=text_batch_size,
        device=device or "auto",
    )
    weight, offset = fit_state_map(
        small,
        large,
        [(query_prompt, text) for text in texts],
        ridge=ridge,
        unit_length=sae.normalize_inputs,
    )
    query_head_kwargs = {name: value for name, value in shared.items() if name not in ("trainable", "k")}
    head = stitched_query_head(sae, weight, offset, **query_head_kwargs)

    query = SparseEncoder(
        modules=[Transformer(query_model_name_or_path, max_seq_length=length), head],
        prompts=registered_prompts({"query": query_prompt}),
        similarity_fn_name="dot",
        device=device,
    )

    return combine_encoders(query, document, shared_vocabulary=False)
