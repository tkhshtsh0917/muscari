"""Explain a match under an SAE: the latents two texts share and the tokens behind them.

A latent has no name, so a sparse vector over latents does not say why two texts score well
together. Pairing each shared latent with the token of either text on which it is strongest
does: a latent that links two different tokens is a match no exact-term index would find, and
a query that shares no latent with its relevant document fails before any weighting does.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ..encoding import EncoderActivationSource
from ..sae import ExportedSAE


class TokenLatents(NamedTuple):
    """The content tokens of one text and what the SAE makes of each.

    Attributes:
        tokens: the tokenizer's token behind each row.
        features: ``(n_content_tokens, num_latents)`` activations, on the SAE's device.
    """

    tokens: list[str]
    features: torch.Tensor


class SharedLatent(NamedTuple):
    """One latent that is active in both texts.

    Attributes:
        latent: index of the latent.
        weight: product of the two texts' pooled weights for it. Over all shared latents the
            weights add up to the dot product of the pooled vectors.
        query_token: the token of the query on which the latent is strongest.
        document_token: the same for the document.
    """

    latent: int
    weight: float
    query_token: str
    document_token: str


@torch.no_grad()
def token_latents(
    source: EncoderActivationSource,
    sae: ExportedSAE,
    text: str,
    *,
    prompt: str = "",
) -> TokenLatents:
    """Encode one text and return its content tokens with their latent activations.

    ``prompt`` is prepended as given, or names one of the source's prompts. The activations are
    dense, ``num_latents`` values per token, so this is for looking at single texts.
    """
    batch = source.encode_texts([prompt], [text])
    features = sae.encode(batch.activations.to(sae.encoder_weight.device))
    tokens = source.tokenizer.convert_ids_to_tokens(batch.token_ids.tolist())

    return TokenLatents(tokens, features)


def _pooled(side: TokenLatents) -> tuple[torch.Tensor, torch.Tensor]:
    """Per latent, the maximum over the tokens of ``log1p(activation)`` and the token that has it."""
    weights, rows = torch.log1p(side.features).max(dim=0)

    return weights, rows


@torch.no_grad()
def shared_latents(
    source: EncoderActivationSource,
    sae: ExportedSAE,
    query: str,
    document: str,
    *,
    query_prompt: str = "",
    document_prompt: str = "",
    top: int | None = 10,
) -> list[SharedLatent]:
    """The latents active in both texts, largest contribution to their score first.

    Each text is pooled as an SAE-based retriever pools it before any training: the maximum over
    the content tokens of ``log1p(activation)``. The score of the pair is the dot product of the
    two pooled vectors, and a shared latent contributes the product of its two weights.

    Args:
        source: the encoder the SAE was trained on.
        sae: an exported SAE.
        query: the first text.
        document: the second text.
        query_prompt: prompt the encoder expects for queries, or the name of one of the
            source's prompts.
        document_prompt: the same for documents.
        top: how many latents to return; ``None`` for all of them.

    Returns:
        One entry per shared latent; empty when the texts share none or one of them has no
        content token.
    """
    query_side = token_latents(source, sae, query, prompt=query_prompt)
    document_side = token_latents(source, sae, document, prompt=document_prompt)
    if not query_side.tokens or not document_side.tokens:
        return []

    query_weights, query_rows = _pooled(query_side)
    document_weights, document_rows = _pooled(document_side)
    products = query_weights * document_weights

    shared = int((products > 0).sum())
    values, latents = products.topk(shared if top is None else min(top, shared))

    return [
        SharedLatent(
            latent,
            value,
            query_side.tokens[int(query_rows[latent])],
            document_side.tokens[int(document_rows[latent])],
        )
        for value, latent in zip(values.tolist(), latents.tolist(), strict=True)
    ]
