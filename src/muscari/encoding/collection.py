"""Feed a stream of ``(kind, text)`` pairs through an activation source, pool by pool."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

from .batches import EncodedBatch, EncodedText, group_by_kind

# Texts are length-sorted inside pools of this many forward passes to limit padding.
POOL_BATCHES = 16


class TextCollector:
    """Mixin that streams and collects activations; the class using it provides ``encode_texts``."""

    text_batch_size: int
    prompts: dict[str, str]

    def encode_texts(self, kinds: list[str], texts: list[str]) -> EncodedBatch:
        raise NotImplementedError

    def stream(self, texts: Iterable[tuple[str, str]]) -> Iterator[torch.Tensor]:
        """Yield one activation tensor per forward pass.

        Texts are gathered into pools and sorted by length inside each pool so that a forward
        pass pads as little as possible. The output therefore follows the document order only
        loosely and consecutive rows are strongly correlated; pass it through
        ``shuffled_batches`` before training.
        """
        for pool in self._pools(texts):
            for batch, _ in self._encode_pool(pool):
                yield batch.activations

    def collect(self, texts: Iterable[tuple[str, str]], n_tokens: int) -> torch.Tensor:
        """Collect up to ``n_tokens`` activations into one CPU tensor, for evaluation.

        Raises:
            ValueError: if the text source produces no activations at all.
        """
        return torch.cat([text.activations for text in self.collect_texts(texts, n_tokens)])

    def collect_by_kind(self, texts: Iterable[tuple[str, str]], n_tokens: int) -> dict[str, torch.Tensor]:
        """Collect up to ``n_tokens`` activations in total, grouped by the kind of their text.

        The groups keep the proportions in which the kinds occur in ``texts``, so that an
        evaluation can be reported per side (queries, documents) as well as overall. Each value
        is a CPU tensor ``(n, d_in)``.

        Raises:
            ValueError: if the text source produces no activations at all.
        """
        return group_by_kind(self.collect_texts(texts, n_tokens))

    def collect_texts(self, texts: Iterable[tuple[str, str]], n_tokens: int) -> list[EncodedText]:
        """Collect texts one by one until ``n_tokens`` activations have been gathered.

        Text boundaries are kept, which is what an evaluation of pooled, per-text vectors
        needs. Texts without content tokens are left out, and the last text is cut where the
        token budget ends.

        Raises:
            ValueError: if the text source produces no activations at all.
        """
        collected: list[EncodedText] = []
        remaining = n_tokens

        for text in self._encoded_texts(texts):
            if remaining <= 0:
                return collected

            collected.append(EncodedText(text.kind, text.activations[:remaining], text.token_ids[:remaining]))
            remaining -= collected[-1].activations.shape[0]

        if not collected:
            raise ValueError("No activations collected; the text source is empty.")

        return collected

    def _encoded_texts(self, texts: Iterable[tuple[str, str]]) -> Iterator[EncodedText]:
        """Every text with at least one content token, split out of its forward pass."""
        for pool in self._pools(texts):
            for batch, kinds in self._encode_pool(pool):
                lengths = batch.tokens_per_text.tolist()
                rows = batch.activations.cpu().split(lengths)
                ids = batch.token_ids.split(lengths)

                for kind, text_rows, text_ids in zip(kinds, rows, ids, strict=True):
                    if text_rows.shape[0]:
                        yield EncodedText(kind, text_rows, text_ids)

    def _encode_pool(self, pool: list[tuple[str, str]]) -> Iterator[tuple[EncodedBatch, list[str]]]:
        """Yield ``(batch, kinds)`` for each forward pass over ``pool`` that produced activations."""
        pool.sort(key=lambda item: len(self.prompts.get(item[0], item[0])) + len(item[1]))

        for start in range(0, len(pool), self.text_batch_size):
            chunk = pool[start : start + self.text_batch_size]
            kinds = [kind for kind, _ in chunk]
            batch = self.encode_texts(kinds, [text for _, text in chunk])

            if batch.activations.shape[0]:
                yield batch, kinds

    def _pools(self, texts: Iterable[tuple[str, str]]) -> Iterator[list[tuple[str, str]]]:
        pool: list[tuple[str, str]] = []
        pool_size = self.text_batch_size * POOL_BATCHES

        for item in texts:
            pool.append(item)
            if len(pool) >= pool_size:
                yield pool
                pool = []

        if pool:
            yield pool
