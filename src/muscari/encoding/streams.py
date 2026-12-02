"""Transform a stream of activation tensors before an SAE trains on it."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
import torch.nn.functional as F


def unit_length(batches: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Scale every activation of every batch to unit length.

    Training an SAE on these makes its features independent of the length of an activation.
    Gao et al. normalise their inputs this way after removing the mean over the dimensions;
    LightOn's SlideOn trains its SAE on unit-length token embeddings. Here the mean is left to
    the decoder bias. An SAE trained this way must be saved with ``normalize_inputs: true``.
    """
    for batch in batches:
        yield F.normalize(batch, dim=-1)


class _ShuffleBuffer:
    """A fixed buffer of activation rows that emits random batches and keeps the rest."""

    def __init__(self, batch_tokens: int, buffer_tokens: int, seed: int) -> None:
        self.batch_tokens = batch_tokens
        self.buffer_tokens = buffer_tokens
        self.generator = torch.Generator().manual_seed(seed)
        self.storage: torch.Tensor | None = None
        self.filled = 0

    def add(self, activations: torch.Tensor) -> Iterator[torch.Tensor]:
        """Copy ``activations`` in, emitting a random half of the buffer whenever it fills up."""
        if self.storage is None:
            self.storage = activations.new_empty((self.buffer_tokens, activations.shape[1]))

        offset = 0
        while offset < activations.shape[0]:
            take = min(self.buffer_tokens - self.filled, activations.shape[0] - offset)
            self.storage[self.filled : self.filled + take] = activations[offset : offset + take]
            self.filled += take
            offset += take

            if self.filled == self.buffer_tokens:
                yield from self.emit(self.buffer_tokens // 2)

    def emit(self, n_rows: int) -> Iterator[torch.Tensor]:
        """Emit the whole batches that fit in ``n_rows`` random rows and compact the rest to the front."""
        if self.storage is None:
            return

        n_emit = (n_rows // self.batch_tokens) * self.batch_tokens
        permutation = torch.randperm(self.filled, generator=self.generator).to(self.storage.device)

        for start in range(0, n_emit, self.batch_tokens):
            yield self.storage[permutation[start : start + self.batch_tokens]]

        kept = self.storage[permutation[n_emit:]]
        self.filled = kept.shape[0]
        self.storage[: self.filled] = kept


def shuffled_batches(
    stream: Iterable[torch.Tensor],
    *,
    batch_tokens: int,
    buffer_tokens: int,
    seed: int = 42,
) -> Iterator[torch.Tensor]:
    """Mix activations from many documents and emit batches of exactly ``batch_tokens`` rows.

    Tokens of one document are highly correlated. They are accumulated in a buffer of
    ``buffer_tokens`` rows; whenever it fills up, a random half is emitted and the other half
    stays to be mixed with the next refill. When the stream ends the rest is emitted and the
    final partial batch is dropped. Every activation is emitted at most once.

    The buffer is allocated once on the device of the first tensor. Peak memory is about 1.5
    times ``buffer_tokens * d * 4`` bytes.

    Raises:
        ValueError: if ``buffer_tokens`` is smaller than two batches.
    """
    if batch_tokens < 1:
        raise ValueError("batch_tokens must be positive.")
    if buffer_tokens < 2 * batch_tokens:
        raise ValueError("buffer_tokens must be at least 2 * batch_tokens.")

    buffer = _ShuffleBuffer(batch_tokens, buffer_tokens, seed)

    for activations in stream:
        yield from buffer.add(activations)

    yield from buffer.emit(buffer.filled)
