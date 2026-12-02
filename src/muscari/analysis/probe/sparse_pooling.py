"""Pool the SAE activations of one forward pass per text: maximum of ``log1p`` and plain sum."""

from __future__ import annotations

import torch

from ...encoding import EncodedBatch
from ...sae import ExportedSAE


class SparsePooling:
    """Encodes the content tokens of ``batch`` in chunks and pools the firings per text.

    Attributes:
        original: ``(texts, d_in)`` sum of the content states of each text.
        reconstructed: ``(texts, d_in)`` sum of their reconstructions by the SAE.
    """

    def __init__(self, sae: ExportedSAE, batch: EncodedBatch, token_chunk: int) -> None:
        device = sae.encoder_weight.device
        n_texts = batch.tokens_per_text.shape[0]
        self.num_latents = sae.num_latents

        self.reconstructed = torch.zeros((n_texts, sae.d_in), device=device)
        self.original = torch.zeros_like(self.reconstructed)
        self._keys: list[torch.Tensor] = []
        self._logs: list[torch.Tensor] = []
        self._raw: list[torch.Tensor] = []

        activations = batch.activations.to(device)
        text_index = torch.repeat_interleave(torch.arange(n_texts), batch.tokens_per_text)
        for begin in range(0, activations.shape[0], token_chunk):
            self._add(sae, activations[begin : begin + token_chunk], text_index[begin : begin + token_chunk])

        self._reduce(n_texts)

    def _add(self, sae: ExportedSAE, chunk: torch.Tensor, rows_of_chunk: torch.Tensor) -> None:
        device = chunk.device
        features = sae.encode(chunk)
        self.reconstructed.index_add_(0, rows_of_chunk.to(device), sae.reconstruct(chunk, features))
        self.original.index_add_(0, rows_of_chunk.to(device), chunk)

        rows, latents = (features > 0).nonzero(as_tuple=True)
        self._keys.append(rows_of_chunk[rows.cpu()] * self.num_latents + latents.cpu())
        self._logs.append(torch.log1p(features[rows, latents]).float().cpu())
        self._raw.append(features[rows, latents].float().cpu())

    def _reduce(self, n_texts: int) -> None:
        """One entry per ``(text, latent)``: the maximum of the logs and the sum of the activations."""
        if self._keys:
            self.keys, inverse = torch.cat(self._keys).unique(return_inverse=True)
            empty = torch.zeros(self.keys.shape[0])
            self.maxima = empty.clone().scatter_reduce_(0, inverse, torch.cat(self._logs), "amax")
            self.sums = empty.clone().scatter_add_(0, inverse, torch.cat(self._raw))
        else:
            self.keys, self.maxima, self.sums = torch.zeros(0, dtype=torch.long), torch.zeros(0), torch.zeros(0)

        self.boundaries = torch.searchsorted(self.keys, torch.arange(n_texts + 1) * self.num_latents)

    def text(self, row: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Active latents of the text in ``row``, ascending, with their maxima and sums."""
        span = slice(int(self.boundaries[row]), int(self.boundaries[row + 1]))
        return self.keys[span] % self.num_latents, self.maxima[span], self.sums[span]
