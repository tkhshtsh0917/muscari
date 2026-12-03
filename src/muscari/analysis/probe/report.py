"""Rerank candidates with a frozen encoder and an SAE, without any retrieval training.

Reconstruction error says how close the SAE's output is to the encoder's. It does not say
whether what is lost matters. ``probe_reranking`` asks two questions that do bear on retrieval,
on a reranking dataset where every query comes with its own candidate documents:

* Does the encoder still rank well when its token states are replaced by the SAE's
  reconstruction? This is the counterpart, for an embedding model, of the language-model loss
  recovered that is reported for SAEs on language models.
* How well do the SAE's features rank on their own, pooled the way an SAE-based sparse
  retriever pools them, before that retriever is trained?
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ...encoding import EncoderActivationSource
from ...sae import ExportedSAE
from ..latent_terms import LatentTermBM25
from .collection import PooledCollection, pool_collection, summed
from .examples import RerankingExample
from .masking import masked_record, without
from .pooling import VARIANTS
from .scoring import fuse_scores, reciprocal_rank_fusion, sparse_scores
from .settings import HYBRID_DENSE_WEIGHTS, BM25Settings
from .summary import result
from .tally import Tally


def _score_example(
    example: RerankingExample,
    shuffle: torch.Tensor,
    collection: PooledCollection,
    bm25: LatentTermBM25,
    tally: Tally,
) -> None:
    """Rank the candidates of one query in every way the probe reports."""
    candidates = [collection.documents[example.documents[int(position)]] for position in shuffle]
    labels = torch.tensor(example.labels)[shuffle]
    query = collection.queries[example.query]

    embeddings = torch.stack([candidate.embeddings for candidate in candidates]).double()
    dense = {}
    for index, variant in enumerate(VARIANTS):
        query_embedding = query.embeddings[index].double().unsqueeze(0)
        dense[variant] = torch.cosine_similarity(embeddings[:, index], query_embedding, dim=1)
        tally.add(variant, dense[variant], labels)

    sparse = {name: sparse_scores(query, candidates, weight) for name, weight in collection.weights.items()}
    for name, scores in sparse.items():
        tally.add(name, scores, labels)

    summed_candidates = [summed(candidate) for candidate in candidates]
    tally.add("bm25", bm25.scores(summed(query), summed_candidates), labels)
    tally.add("sum_dot", bm25.dot(summed(query), summed_candidates), labels)

    tally.add("rrf", reciprocal_rank_fusion([dense["original"], sparse["plain"]]), labels)
    for weight in HYBRID_DENSE_WEIGHTS:
        tally.add(f"weighted-{weight}", fuse_scores(dense["original"], sparse["plain"], weight), labels)


def probe_reranking(
    source: EncoderActivationSource,
    sae: ExportedSAE,
    examples: Sequence[RerankingExample],
    *,
    query_kind: str = "",
    document_kind: str = "",
    k: int = 10,
    seed: int = 42,
    bm25: BM25Settings | None = None,
    masked_latents: Sequence[int] = (),
) -> dict[str, Any]:
    """Rerank the candidates of every query densely and sparsely, with nothing trained.

    Args:
        source: the encoder the SAE was trained on.
        sae: the exported SAE.
        examples: queries with candidates and binary labels.
        query_kind: the prompt to prepend to queries, or the name of a prompt in ``source.prompts``.
        document_kind: the same for documents.
        k: cut-off of nDCG and MRR.
        seed: candidates are shuffled with this seed before ranking, so that ties are not
            broken by the order of the dataset.
        bm25: the BM25 over summed activations to report; default ``BM25Settings()``.
        masked_latents: latents to leave out of every sparse vector, as ``masked_latents``
            does in an SAE head. The dense rankings do not change.

    Returns:
        Every nDCG@k and MRR@k below is a mean over the queries and comes with its standard
        error under the key ``<metric>_stderr``.

        ``dense``: for each of ``original``, ``spliced`` and ``empty`` (see ``PooledText``),
        nDCG@k and MRR@k of ranking by cosine similarity of the sentence embeddings, and
        ``recovered``: ``(spliced - empty) / (original - empty)`` for each metric, the share
        of the encoder's ranking quality that survives the SAE, with 1 for all of it.
        ``cosine`` holds the similarity between the original and the spliced embedding of the
        same text.

        ``hybrid``: nDCG@k and MRR@k of rankings that fuse ``dense.original`` with
        ``sparse.plain``, both of which come from one pass through the encoder. ``rrf`` is
        reciprocal rank fusion, which has nothing to tune. ``weighted`` maps a weight of the
        dense score, from 0.1 to 0.9, to the ranking by ``fuse_scores``; choose the weight on
        one split and report it on another. Every entry also holds ``over_dense`` and
        ``over_sparse``: the mean per-query gain over each fused ranking, with the standard
        error of that paired difference.

        ``sparse``: nDCG@k and MRR@k of ranking by the dot product of the pooled sparse
        vectors: ``plain`` as they are, and ``idf`` with every latent weighted by
        ``ln(1 + (N - df + 0.5) / (df + 0.5))``, where ``df`` is the number of the ``N``
        distinct candidate documents it is active in. ``l0`` is the mean number of active
        latents of a query and of a document. ``bm25`` ranks by BM25 over summed activations as
        ``muscari.analysis.latent_terms`` describes, with the settings of ``bm25``; it also
        holds ``over_plain``, ``over_idf`` and ``over_dense``, its paired gains over those
        rankings, and ``majority_latents``, the number of latents active in more than half of
        the documents, for which the paper's IDF is negative. ``sum_dot`` ranks by the inner
        product of the same weights. ``flops`` is the sum over latents of the share of
        queries times the share of documents in which the latent is active. ``masked_latents``
        lists the latents that were left out, each with those two shares and its part of
        ``flops`` before it was removed.

    Raises:
        ValueError: if ``examples`` is empty or a masked latent is outside the SAE.
    """
    if not examples:
        raise ValueError("examples is empty.")

    collection = pool_collection(source, sae, examples, query_kind, document_kind)
    report = probe_collection(without(collection, masked_latents), examples, k=k, seed=seed, bm25=bm25)
    report["sparse"]["masked_latents"] = masked_record(collection, masked_latents)

    return report


def probe_collection(
    collection: PooledCollection,
    examples: Sequence[RerankingExample],
    *,
    k: int = 10,
    seed: int = 42,
    bm25: BM25Settings | None = None,
) -> dict[str, Any]:
    """The rankings of ``probe_reranking`` for texts that are already pooled.

    Pooling is the expensive part, so several maskings of one collection can be compared by
    pooling once with ``pool_collection`` and passing ``without(collection, latents)`` here.
    """
    settings = bm25 or BM25Settings()
    latent_terms = collection.bm25(
        k1=settings.k1, b=settings.b, transform=settings.transform, idf_form=settings.idf_form
    )

    generator = torch.Generator().manual_seed(seed)
    tally = Tally(k)
    for example in examples:
        shuffle = torch.randperm(len(example.documents), generator=generator)
        _score_example(example, shuffle, collection, latent_terms, tally)

    return result(examples, collection, latent_terms, tally, settings)
