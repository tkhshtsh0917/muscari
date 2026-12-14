"""How dense a sparse encoder's vectors are, and where the logits of a vocabulary head lie."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder

from ...heads.routes import head_of
from ...heads.vocabulary import VocabularyPooling, sample_content_logits


def encode_side(model: SparseEncoder, texts: Sequence[str], kind: str, batch_size: int) -> torch.Tensor:
    """Dense float32 vectors ``(len(texts), dimension)`` of ``texts``, on the CPU.

    ``kind="query"`` encodes them as queries, any other ``kind`` as documents.
    """
    encode = model.encode_query if kind == "query" else model.encode_document
    vectors = encode(list(texts), batch_size=batch_size, convert_to_tensor=True, convert_to_sparse_tensor=False)

    return vectors.float().cpu()


def _side(vectors: torch.Tensor, dense_share: float) -> dict[str, Any]:
    active = vectors > 0
    per_text = active.sum(dim=1).float()
    share = active.float().mean(dim=0)

    return {
        "texts": int(vectors.shape[0]),
        "nonzero_mean": float(per_text.mean()),
        "nonzero_median": float(per_text.median()),
        "nonzero_p95": float(torch.quantile(per_text, 0.95)),
        "density": float(per_text.mean() / vectors.shape[1]),
        "weight_mean": float(vectors[active].mean()) if bool(active.any()) else 0.0,
        "weight_max": float(vectors.max()),
        "dense_dimensions": int((share >= dense_share).sum()),
        "unused_dimensions": int((share == 0).sum()),
        # The quantity a FLOPS regulariser penalises: the squared mean weight of every dimension.
        "flops_regulariser": float(vectors.mean(dim=0).square().sum()),
    }


@torch.no_grad()
def head_report(
    model: SparseEncoder,
    queries: Sequence[str],
    documents: Sequence[str],
    *,
    batch_size: int = 16,
    dense_share: float = 0.5,
) -> dict[str, Any]:
    """How dense the model's vectors are on ``queries`` and ``documents``.

    For each side: the number of non-zero dimensions per text, its share of all dimensions
    (``density``), the weights, how many dimensions are non-zero in at least ``dense_share`` of
    the texts and how many in none, and the value a FLOPS regulariser would see. ``avg_flops`` is
    the expected number of dimensions a query and a document share, the sum over dimensions of
    the two shares of texts in which the dimension is non-zero.
    """
    if not queries or not documents:
        raise ValueError("head_report needs at least one query and one document.")

    query_vectors = encode_side(model, queries, "query", batch_size)
    document_vectors = encode_side(model, documents, "document", batch_size)
    shares = [(vectors > 0).float().mean(dim=0) for vectors in (query_vectors, document_vectors)]

    return {
        "dimensions": int(query_vectors.shape[1]),
        "dense_share": dense_share,
        "query": _side(query_vectors, dense_share),
        "document": _side(document_vectors, dense_share),
        "avg_flops": float((shares[0] * shares[1]).sum()),
    }


@torch.no_grad()
def logit_report(
    model: SparseEncoder,
    documents: Sequence[str],
    *,
    quantiles: Sequence[float] = (0.5, 0.9, 0.99, 0.999, 0.9999),
    shifts: Sequence[float] = (),
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Where the content-token logits of a vocabulary head lie, before its shift.

    ``quantiles`` maps each quantile to the logit there; a shift set to that logit lets the
    remaining share through. ``active_share`` gives, for the head's own shift, for zero and for
    every value in ``shifts``, the share of ``(token, vocabulary)`` logits above it, which is
    the share of entries that are non-zero before the per-token fan-out and the pooling.
    SPARSEUP sets the shift near the 99.9th percentile; Geng and Yang report a flat optimum when
    30% to 50% of the entries are active at the start, for a different head and loss.

    Raises:
        TypeError: if the model's document head is not a ``VocabularyPooling``.
    """
    head = head_of(model, "document")
    if not isinstance(head, VocabularyPooling):
        raise TypeError("logit_report needs a model whose document head is a VocabularyPooling.")

    values = sample_content_logits(model, documents, batch_size=batch_size, seed=seed)
    candidates = sorted({0.0, float(head.shift), *(float(shift) for shift in shifts)})

    return {
        "sampled_logits": int(values.numel()),
        "shift": float(head.shift),
        "fan_out": head.fan_out,
        "mean": float(values.mean()),
        "std": float(values.std()),
        "max": float(values.max()),
        "quantiles": {str(q): float(torch.quantile(values, q)) for q in quantiles},
        "active_share": {str(shift): float((values > shift).float().mean()) for shift in candidates},
    }
