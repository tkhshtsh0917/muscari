"""Sparse vectors in the form that search engines and their client libraries take."""

from __future__ import annotations

from collections.abc import Iterator

import torch


def _rows(vectors: torch.Tensor) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """``(dimensions, weights)`` of the non-zero entries of each row."""
    if not vectors.is_sparse:
        for row in vectors.reshape(-1, vectors.shape[-1]):
            dimensions = row.nonzero(as_tuple=True)[0]
            yield dimensions, row[dimensions]

        return

    matrix = vectors.coalesce()
    if matrix.dim() == 1:
        yield matrix.indices()[0], matrix.values()
        return

    rows, dimensions = matrix.indices()
    bounds = torch.searchsorted(rows, torch.arange(matrix.shape[0] + 1, device=rows.device)).tolist()

    for start, end in zip(bounds, bounds[1:], strict=False):
        yield dimensions[start:end], matrix.values()[start:end]


def keyed_weights(vectors: torch.Tensor, top_k: int | None = None) -> list[list[tuple[str, float]]]:
    """Each row of ``vectors`` as ``(key, weight)`` pairs, the largest weight first.

    The key is the index of the dimension as a string, whatever the head: a vocabulary id, an SAE
    latent or a product code. This is the "decoded" form that the Elasticsearch, OpenSearch and
    Seismic helpers of Sentence Transformers take. ``SparseEncoder.decode`` produces the same form
    by looking every index up in the tokenizer, which names the latents of an SAE head after
    unrelated vocabulary tokens, or ``None`` beyond the vocabulary; with those heads use this
    function instead.

    Args:
        vectors: ``(texts, dimension)`` or ``(dimension,)``, dense or a sparse COO tensor as
            ``SparseEncoder.encode`` returns it.
        top_k: keep at most this many entries per row; all non-zero entries by default.
    """
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")

    keyed = []

    for dimensions, weights in _rows(vectors.detach().cpu()):
        kept = weights != 0
        weights, order = weights[kept].sort(descending=True, stable=True)
        pairs = zip(dimensions[kept][order].tolist(), weights.tolist(), strict=True)
        keyed.append([(str(dimension), weight) for dimension, weight in pairs][:top_k])

    return keyed
