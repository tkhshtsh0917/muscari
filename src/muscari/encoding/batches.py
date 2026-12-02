"""What an activation source returns: activations of a forward pass, or of one text."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import NamedTuple

import torch


class EncodedBatch(NamedTuple):
    """Content-token activations of one forward pass.

    Attributes:
        activations: float32 ``(n_content_tokens, d_in)`` on the encoder's device; rows follow
            the batch order, then the token order inside each text.
        tokens_per_text: CPU tensor ``(batch,)`` with the number of rows of each text.
        token_ids: CPU tensor ``(n_content_tokens,)`` with the vocabulary id behind each row.
        hidden_sums: float32 ``(batch, d_in)`` on the encoder's device: the sum of the hidden
            states over every attended position of a text, special and prompt tokens included.
            Divided by ``attended`` it is the mean-pooled sentence embedding.
        attended: CPU tensor ``(batch,)`` with the number of attended positions of each text.
    """

    activations: torch.Tensor
    tokens_per_text: torch.Tensor
    token_ids: torch.Tensor
    hidden_sums: torch.Tensor
    attended: torch.Tensor


class EncodedText(NamedTuple):
    """Content-token activations of one text, on the CPU.

    ``kind`` is the kind of the text: its prompt, or its label where labels are used.
    """

    kind: str
    activations: torch.Tensor
    token_ids: torch.Tensor


def group_by_kind(texts: Iterable[EncodedText]) -> dict[str, torch.Tensor]:
    """Concatenate the activations of ``texts`` per kind, in order of first appearance."""
    groups: dict[str, list[torch.Tensor]] = defaultdict(list)

    for text in texts:
        groups[text.kind].append(text.activations)

    return {kind: torch.cat(parts) for kind, parts in groups.items()}
