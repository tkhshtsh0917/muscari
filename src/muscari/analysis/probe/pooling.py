"""Reduce each text to the sparse vector and the sentence embeddings a retriever would keep."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from ...encoding import EncodedBatch, EncoderActivationSource
from ...sae import ExportedSAE
from .sparse_pooling import SparsePooling


class PooledText(NamedTuple):
    """What a retriever would keep of one text.

    Attributes:
        indices: ``(nnz,)`` latents active on at least one content token, ascending.
        values: ``(nnz,)`` the maximum over the content tokens of ``log1p(activation)``.
        embeddings: ``(3, d_in)`` mean-pooled sentence embeddings in the order of ``VARIANTS``:
            from the encoder's own token states, with the content tokens replaced by the SAE's
            reconstruction, and with them replaced by the SAE's decoder bias, which is what the
            SAE returns for an empty code.
        sums: ``(nnz,)`` the sum over the content tokens of the activation, the quantity that
            ``muscari.analysis.latent_terms`` scores; ``None`` when it was not computed.
    """

    indices: torch.Tensor
    values: torch.Tensor
    embeddings: torch.Tensor
    sums: torch.Tensor | None = None


VARIANTS = ("original", "spliced", "empty")


def _embeddings(batch: EncodedBatch, sae: ExportedSAE, pooling: SparsePooling) -> torch.Tensor:
    """``(texts, 3, d_in)`` mean-pooled embeddings in the order of ``VARIANTS``, on the CPU."""
    device = sae.encoder_weight.device
    attended = batch.attended.to(device).unsqueeze(1)
    content = batch.tokens_per_text.to(device).unsqueeze(1)
    sums = batch.hidden_sums.to(device)
    original, reconstructed = pooling.original, pooling.reconstructed

    return torch.stack(
        [
            sums / attended,
            (sums - original + reconstructed) / attended,
            (sums - original + content * sae.decoder_bias) / attended,
        ],
        dim=1,
    ).cpu()


@torch.no_grad()
def pool_texts(
    source: EncoderActivationSource,
    sae: ExportedSAE,
    kind: str,
    texts: Sequence[str],
    token_chunk: int = 2048,
) -> list[PooledText]:
    """Encode ``texts`` and reduce each one to its sparse vector and its sentence embeddings.

    The sparse vector is the one an SAE-based sparse retriever starts from: ``log1p`` of the
    SAE's activations, then the maximum over the content tokens. The sentence embeddings are
    means over every attended position, which is the pooling of the ruri family and of most
    encoders trained as embedding models; they mean little for an encoder that was not.

    The SAE must have been trained on ``last_hidden_state`` for the embeddings to be valid.
    """
    pooled: list[PooledText | None] = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda position: len(texts[position]))

    for start in range(0, len(order), source.text_batch_size):
        positions = order[start : start + source.text_batch_size]
        batch = source.encode_texts([kind] * len(positions), [texts[position] for position in positions])

        pooling = SparsePooling(sae, batch, token_chunk)
        embeddings = _embeddings(batch, sae, pooling)

        for row, position in enumerate(positions):
            indices, maxima, sums = pooling.text(row)
            pooled[position] = PooledText(indices, maxima, embeddings[row], sums)

    return [text for text in pooled if text is not None]
