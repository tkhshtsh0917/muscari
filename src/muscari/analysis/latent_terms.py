"""BM25 over the latents of an SAE, as Latent Terms scores a frozen retriever.

Clavié, Lee, Shakir and Kato (arXiv 2605.29384) train a Top-K SAE on the token states of a
frozen dense retriever and use its latents as index terms, with no retrieval training. A text
becomes one weight per latent: the activations of its tokens are summed and passed through a
concave function, the square root by default,

    w_j(x) = phi(sum_i z_ij).

A document's weights take the place of term frequencies in Okapi BM25, and the query's weights
multiply each term of the sum:

    score(Q, D) = sum_j w_j(Q) * IDF(j) * w_j(D) * (k1 + 1) / (w_j(D) + k1 * (1 - b + b * |D| / avgdl))
    IDF(j) = log((N - n_j + 0.5) / (n_j + 0.5))

where ``n_j`` counts the ``N`` documents in which latent ``j`` is active. The paper's defaults
are ``k1 = 8`` and ``b = 0.7``.

That IDF is negative for a latent active in more than half of the documents, which words rarely
are and latents of an SAE can be: a document is then ranked lower for sharing such a latent with
the query. The default here is therefore ``idf_form="lucene"``, ``log(1 + (N - n_j + 0.5) /
(n_j + 0.5))``, which is never negative; that is this project's choice and differs from the
paper. ``idf_form="okapi"`` gives the paper's formula.

The paper does not define the length ``|D|``. Here it is the sum of the document's weights and
``avgdl`` is its mean over the documents; that is this project's choice. The collection is
whatever documents the caller scores, which for reranking are the candidates of all queries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import torch

from .term_weights import IDF_FORMS, TRANSFORMS, SparseText


@dataclass(frozen=True)
class LatentTermBM25:
    """BM25 with the paper's defaults over a fixed set of documents.

    Args:
        documents: the collection; every document as its active latents and their summed
            activations.
        num_latents: size of the SAE's dictionary.
        k1: BM25's saturation.
        b: BM25's length normalisation.
        transform: name of ``phi`` in ``TRANSFORMS``.
        idf_form: name of the IDF in ``IDF_FORMS``; ``"lucene"`` is never negative and
            ``"okapi"`` is the paper's.

    Raises:
        ValueError: if ``documents`` is empty, or ``transform`` or ``idf_form`` is unknown.
    """

    documents: Sequence[SparseText]
    num_latents: int
    k1: float = 8.0
    b: float = 0.7
    transform: str = "sqrt"
    idf_form: str = "lucene"

    def __post_init__(self) -> None:
        if not self.documents:
            raise ValueError("BM25 needs at least one document for its statistics.")
        if self.transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {sorted(TRANSFORMS)}, got {self.transform!r}.")
        if self.idf_form not in IDF_FORMS:
            raise ValueError(f"idf_form must be one of {sorted(IDF_FORMS)}, got {self.idf_form!r}.")

    def weights(self, text: SparseText) -> torch.Tensor:
        """``phi`` of the summed activations of one text."""
        return TRANSFORMS[self.transform](text[1].double())

    @cached_property
    def document_frequency(self) -> torch.Tensor:
        """Number of documents in which each latent is active."""
        frequency = torch.zeros(self.num_latents, dtype=torch.float64)
        for indices, _ in self.documents:
            frequency[indices] += 1

        return frequency

    @cached_property
    def idf(self) -> torch.Tensor:
        """IDF of every latent over the documents, in the form ``idf_form`` names."""
        return IDF_FORMS[self.idf_form](self.document_frequency, len(self.documents))

    @property
    def majority_latents(self) -> int:
        """Latents active in more than half of the documents, whose Okapi IDF is negative."""
        return int((self.document_frequency > len(self.documents) / 2).sum())

    @cached_property
    def average_length(self) -> float:
        """Mean over the documents of the sum of their weights."""
        return sum(float(self.weights(document).sum()) for document in self.documents) / len(self.documents)

    def _dense_query(self, query: SparseText) -> torch.Tensor:
        dense = torch.zeros(self.num_latents, dtype=torch.float64)
        dense[query[0]] = self.weights(query)
        return dense

    def _flatten(self, candidates: Sequence[SparseText]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Owner row, latent and weight of every active entry of ``candidates``."""
        counts = torch.tensor([indices.shape[0] for indices, _ in candidates])
        owner = torch.repeat_interleave(torch.arange(len(candidates)), counts)
        latents = torch.cat([indices for indices, _ in candidates])
        values = torch.cat([self.weights(candidate) for candidate in candidates])

        return owner, latents, values

    def scores(self, query: SparseText, candidates: Sequence[SparseText]) -> torch.Tensor:
        """BM25 of ``query`` against each of ``candidates``, with the collection's statistics."""
        owner, latents, frequency = self._flatten(candidates)
        lengths = torch.zeros(len(candidates), dtype=torch.float64).index_add_(0, owner, frequency)

        norm = self.k1 * (1.0 - self.b + self.b * lengths[owner] / self.average_length)
        saturated = frequency * (self.k1 + 1.0) / (frequency + norm)
        products = (self._dense_query(query) * self.idf)[latents] * saturated

        return torch.zeros(len(candidates), dtype=torch.float64).index_add_(0, owner, products)

    def dot(self, query: SparseText, candidates: Sequence[SparseText]) -> torch.Tensor:
        """Inner product of the same weights, without IDF, saturation or length normalisation."""
        owner, latents, values = self._flatten(candidates)
        products = self._dense_query(query)[latents] * values

        return torch.zeros(len(candidates), dtype=torch.float64).index_add_(0, owner, products)
