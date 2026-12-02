"""Term weights and IDF forms for BM25 over the latents of an SAE."""

from __future__ import annotations

from collections.abc import Callable

import torch

TRANSFORMS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sqrt": torch.sqrt,
    "log1p": torch.log1p,
    "none": lambda values: values,
}

SparseText = tuple[torch.Tensor, torch.Tensor]  # indices (nnz,) and summed activations (nnz,)


def okapi_idf(document_frequency: torch.Tensor, n_documents: int) -> torch.Tensor:
    """``log((N - n + 0.5) / (n + 0.5))``; negative for a latent active in more than half."""
    frequency = document_frequency.double()
    return torch.log((n_documents - frequency + 0.5) / (frequency + 0.5))


def lucene_idf(document_frequency: torch.Tensor, n_documents: int) -> torch.Tensor:
    """``log(1 + (N - n + 0.5) / (n + 0.5))``; positive for every latent."""
    frequency = document_frequency.double()
    return torch.log1p((n_documents - frequency + 0.5) / (frequency + 0.5))


IDF_FORMS: dict[str, Callable[[torch.Tensor, int], torch.Tensor]] = {"okapi": okapi_idf, "lucene": lucene_idf}
