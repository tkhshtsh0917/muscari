"""Streams of activations: collection, shuffled batches and unit-length rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from tiny import COLUMNS, DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, make_rows

from muscari import iter_texts, shuffled_batches
from muscari.encoding import unit_length

if TYPE_CHECKING:
    from muscari import EncoderActivationSource


def numbered_stream(n_chunks: int, rows: int) -> list[torch.Tensor]:
    """Chunks whose single feature is a unique row id, so emitted rows can be traced."""
    return [torch.arange(i * rows, (i + 1) * rows).float().unsqueeze(1) for i in range(n_chunks)]


def test_stream_covers_every_text_across_pools(source: EncoderActivationSource) -> None:
    texts = list(iter_texts(make_rows(60), COLUMNS))
    expected = sum(len(text.split()) for _, text in texts)

    chunks = list(source.stream(texts))

    assert len(texts) > source.text_batch_size * 16  # more than one length-sorted pool
    assert sum(chunk.shape[0] for chunk in chunks) == expected
    assert source.texts_seen == len(texts)


def test_collect_caps_the_token_count_and_rejects_an_empty_source(source: EncoderActivationSource) -> None:
    texts = list(iter_texts(make_rows(20), COLUMNS))

    assert source.collect(texts, 100).shape == (100, HIDDEN_SIZE)
    assert source.collect(texts, 100).device.type == "cpu"
    with pytest.raises(ValueError, match="No activations"):
        source.collect([], 10)


def test_collect_texts_keeps_text_boundaries_and_cuts_at_the_budget(source: EncoderActivationSource) -> None:
    texts = [
        (QUERY_PROMPT, "東京 求人"),
        (DOCUMENT_PROMPT, "名古屋 営業 開発"),
        (QUERY_PROMPT, ""),
        (QUERY_PROMPT, "経理"),
    ]

    collected = source.collect_texts(texts, 100)
    capped = source.collect_texts(texts, 4)

    # Sorted by length inside the pool; the empty text contributes nothing.
    assert [(text.kind, text.activations.shape[0]) for text in collected] == [
        (QUERY_PROMPT, 1),
        (QUERY_PROMPT, 2),
        (DOCUMENT_PROMPT, 3),
    ]
    assert all(text.token_ids.shape[0] == text.activations.shape[0] for text in collected)
    assert [text.activations.shape[0] for text in capped] == [1, 2, 1]
    with pytest.raises(ValueError, match="No activations"):
        source.collect_texts([(QUERY_PROMPT, "")], 10)


def test_shuffled_batches_emit_every_row_once_in_full_batches() -> None:
    batches = list(shuffled_batches(numbered_stream(40, 10), batch_tokens=16, buffer_tokens=64, seed=42))
    values = torch.cat(batches).flatten()

    assert all(batch.shape == (16, 1) for batch in batches)
    assert values.numel() == 400
    assert values.unique().numel() == 400


def test_shuffled_batches_drop_only_the_final_partial_batch() -> None:
    batches = list(shuffled_batches(numbered_stream(7, 10), batch_tokens=16, buffer_tokens=32, seed=42))
    values = torch.cat(batches).flatten()

    assert values.numel() == 64  # 70 rows, four full batches
    assert values.unique().numel() == 64


def test_shuffled_batches_mix_rows_from_different_chunks() -> None:
    first = next(iter(shuffled_batches(numbered_stream(40, 10), batch_tokens=16, buffer_tokens=64, seed=42)))
    source_chunks = (first.flatten() // 10).unique()

    assert source_chunks.numel() > 2


def test_shuffled_batches_are_reproducible_per_seed() -> None:
    def run(seed: int) -> torch.Tensor:
        return torch.cat(list(shuffled_batches(numbered_stream(20, 10), batch_tokens=8, buffer_tokens=32, seed=seed)))

    assert torch.equal(run(1), run(1))
    assert not torch.equal(run(1), run(2))


def test_emitted_batches_do_not_alias_the_buffer() -> None:
    iterator = shuffled_batches(numbered_stream(40, 10), batch_tokens=16, buffer_tokens=64, seed=42)
    first = next(iterator)
    snapshot = first.clone()
    list(iterator)  # refills and compacts the buffer many times

    assert torch.equal(first, snapshot)


def test_a_chunk_larger_than_the_buffer_is_consumed_completely() -> None:
    stream = [torch.arange(1000).float().unsqueeze(1)]
    values = torch.cat(list(shuffled_batches(stream, batch_tokens=10, buffer_tokens=40, seed=42))).flatten()

    assert values.numel() == 1000
    assert values.unique().numel() == 1000


@pytest.mark.parametrize(("batch_tokens", "buffer_tokens"), [(16, 31), (0, 64)])
def test_invalid_buffer_settings_are_rejected(batch_tokens: int, buffer_tokens: int) -> None:
    with pytest.raises(ValueError):
        list(shuffled_batches([], batch_tokens=batch_tokens, buffer_tokens=buffer_tokens))


def test_unit_length_scales_every_row_and_keeps_the_direction() -> None:
    torch.manual_seed(42)
    batches = [torch.randn(5, 7) * scale for scale in (0.1, 30.0)]

    scaled = list(unit_length(iter(batches)))

    for batch, original in zip(scaled, batches, strict=True):
        assert torch.allclose(batch.norm(dim=-1), torch.ones(5), atol=1e-6)
        assert torch.allclose(batch * original.norm(dim=-1, keepdim=True), original, atol=1e-5)
