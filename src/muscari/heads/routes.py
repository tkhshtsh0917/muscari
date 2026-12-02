"""Separate encoders for queries and documents in one ``SparseEncoder``.

Lassance and Clinchant ("An Efficiency Study for SPLADE Models", 2022) encode queries with a
smaller model than documents: the documents are encoded once, offline, and the query encoder
sets the latency of every search. Sentence Transformers routes ``encode_query`` and
``encode_document`` to different modules with its ``Router``; ``combine_encoders`` builds such a
model from two encoders whose vectors live in the same dimensions.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import Router

ROUTES = ("query", "document")


def is_asymmetric(model: SparseEncoder) -> bool:
    """Whether the model routes queries and documents through different modules."""
    return isinstance(model[0], Router)


def route_modules(model: SparseEncoder, route: str = "document") -> list[Any]:
    """The modules a text of ``route`` passes through; all modules of a model without a ``Router``."""
    if not is_asymmetric(model):
        return list(model)

    router: Any = model[0]
    return list(router.sub_modules[route])


def head_of(model: SparseEncoder, route: str = "document") -> Any:
    """The last module of ``route``, which is the pooling head."""
    return route_modules(model, route)[-1]


def _check_same_vocabulary(query: SparseEncoder, document: SparseEncoder) -> None:
    """Raise unless both tokenizers give every token the same id, as a shared vocabulary head needs."""
    if query.tokenizer.get_vocab() != document.tokenizer.get_vocab():
        raise ValueError(
            "The two encoders have different vocabularies, so the dimensions of their vocabulary heads "
            "mean different tokens."
        )


def combine_encoders(
    query: SparseEncoder,
    document: SparseEncoder,
    *,
    shared_vocabulary: bool = True,
) -> SparseEncoder:
    """One ``SparseEncoder`` that encodes queries with ``query`` and documents with ``document``.

    The two encoders keep their own tokenizer, transformer and head. Their prompts named
    ``query`` and ``document`` are carried over. Nothing aligns the two sides here: train the
    model, typically with the document side as it is and the query side learning to match it.

    Args:
        query: the encoder for queries.
        document: the encoder for documents, with the same number of output dimensions.
        shared_vocabulary: also require identical tokenizer vocabularies, which heads on the
            language-model head need. Pass ``False`` for SAE heads, whose dimensions are the
            latents of one SAE whatever the tokenizer.

    Raises:
        ValueError: if the output dimensions differ, or the vocabularies do when they must agree.
    """
    sizes = (query.get_sentence_embedding_dimension(), document.get_sentence_embedding_dimension())
    if sizes[0] != sizes[1]:
        raise ValueError(f"The query encoder has {sizes[0]} dimensions and the document encoder {sizes[1]}.")
    if shared_vocabulary:
        _check_same_vocabulary(query, document)

    prompts: dict[str, str] = {}
    for name, encoder in zip(ROUTES, (query, document), strict=True):
        if prompt := encoder.prompts.get(name):
            prompts[name] = prompt

    query_modules: list[Any] = list(query)
    document_modules: list[Any] = list(document)
    router = Router.for_query_document(query_modules=query_modules, document_modules=document_modules)

    return SparseEncoder(
        modules=[router],
        prompts=prompts or None,
        similarity_fn_name="dot",
        device=str(document.device),
    )
