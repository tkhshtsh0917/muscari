"""Look at an SAE per latent: how often it fires, where in a text, and on which tokens."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..encoding import EncodedText
from ..sae import ExportedSAE
from .batching import kinds_of, token_batches
from .latent_counts import LatentCounts


def _records(counts: LatentCounts, n_texts: int, top_n: int) -> list[dict[str, Any]]:
    fired = counts.fire_counts.sum(0)
    denominator = fired.clamp_min(1)
    n_tokens = int(counts.kind_tokens.sum())
    half = torch.tensor(0.5, dtype=torch.float64)

    by_kind = (counts.fire_counts.double() / counts.kind_tokens.unsqueeze(1)).tolist()
    mean_activations = (counts.activation_sums / denominator).tolist()
    mean_positions = torch.where(fired > 0, counts.position_sums / denominator, half).tolist()
    first_shares = (counts.first_counts.double() / denominator).tolist()
    last_shares = (counts.last_counts.double() / denominator).tolist()
    text_frequencies = (counts.text_counts.double() / n_texts).tolist()
    top_tokens = counts.top_tokens(top_n)
    fired_list = fired.tolist()

    return [
        {
            "latent": latent,
            "frequency": fired_list[latent] / n_tokens,
            "frequency_by_kind": {kind: by_kind[index][latent] for kind, index in counts.kind_index.items()},
            "text_frequency": text_frequencies[latent],
            "mean_activation": mean_activations[latent],
            "first_token_share": first_shares[latent],
            "last_token_share": last_shares[latent],
            "mean_position": mean_positions[latent],
            "top_tokens": top_tokens.get(latent, []),
        }
        for latent in fired.argsort(descending=True, stable=True).tolist()
    ]


@torch.no_grad()
def latent_statistics(
    sae: ExportedSAE,
    texts: Sequence[EncodedText],
    top_n: int = 10,
    batch_tokens: int = 1024,
) -> list[dict[str, Any]]:
    """For every latent, how often it fires, where in a text, and on which vocabulary tokens.

    A latent can follow a token, a kind of text or a position rather than a meaning. The record
    of a latent holds what is needed to tell these apart:

    ``latent``: its index.
    ``frequency``: the share of tokens it fires on.
    ``frequency_by_kind``: the same share among the tokens of each kind.
    ``text_frequency``: the share of texts in which it fires on at least one token.
    ``mean_activation``: its mean value where it fires (0 if it never does).
    ``first_token_share``, ``last_token_share``: the part of its firings that fall on the first
    and on the last content token of a text. Compare with ``1 / tokens per text``.
    ``mean_position``: the mean relative position of its firings, from 0 for the first token
    of a text to 1 for the last (0.5 if it never fires).
    ``top_tokens``: up to ``top_n`` entries ``{"token_id", "share", "token_rate"}``, where
    ``share`` is the part of the latent's firings that fall on this token and ``token_rate`` is
    the part of this token's occurrences on which the latent fires. A latent with one token at
    a ``share`` and ``token_rate`` near 1 behaves like a vocabulary entry for that token.

    Records are sorted by ``frequency``, highest first. A text cut by ``max_seq_length`` or by the
    token budget of the collection ends early, so its last token is not the end of the original.

    The number of distinct ``(latent, token)`` pairs is kept in memory; a few million evaluated
    tokens are fine.

    Raises:
        ValueError: if ``texts`` is empty or ``top_n`` is not positive.
    """
    if not texts:
        raise ValueError("texts is empty.")
    if top_n < 1:
        raise ValueError("top_n must be positive.")

    vocabulary = int(max(int(text.token_ids.max()) for text in texts)) + 1
    counts = LatentCounts(kinds_of(texts), sae.num_latents, vocabulary)

    for batch in token_batches(texts, batch_tokens):
        counts.add(sae, batch)

    return _records(counts, len(texts), top_n)
