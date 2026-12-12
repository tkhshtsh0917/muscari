"""Which token states the activation source keeps: content tokens, prompts, truncation, layers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT

from muscari import EncoderActivationSource

if TYPE_CHECKING:
    from transformers import BatchEncoding, PreTrainedTokenizerBase


class SlowTokenizer:
    """Wraps the fast tokenizer but, like a slow tokenizer, cannot report character offsets."""

    is_fast = False

    def __init__(self, fast: PreTrainedTokenizerBase) -> None:
        self.fast = fast

    def __call__(self, text: str | list[str], **kwargs: Any) -> BatchEncoding:
        kwargs.pop("return_offsets_mapping", None)
        return self.fast(text, **kwargs)


def reference_hidden(source: EncoderActivationSource, text: str) -> torch.Tensor:
    """Hidden states of every position of one unpadded text, special tokens included."""
    encoding = source.tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        return source.model(**encoding).last_hidden_state[0]


def test_only_content_tokens_are_kept_in_order(source: EncoderActivationSource) -> None:
    texts = ["東京 求人 検索", "名古屋 営業"]
    activations = source.encode_texts([DOCUMENT_PROMPT, QUERY_PROMPT], texts).activations

    # Positions: [CLS], prompt, words..., [SEP]. Only the words remain.
    first = reference_hidden(source, DOCUMENT_PROMPT + texts[0])[2:5]
    second = reference_hidden(source, QUERY_PROMPT + texts[1])[2:4]

    assert activations.shape == (5, HIDDEN_SIZE)
    assert activations.dtype == torch.float32
    assert torch.allclose(activations, torch.cat([first, second]), atol=1e-5)
    assert (source.texts_seen, source.tokens_seen) == (2, 5)


def test_prompt_tokens_can_be_kept(source: EncoderActivationSource) -> None:
    source.include_prompt = True
    activations = source.encode_texts([DOCUMENT_PROMPT, QUERY_PROMPT], ["東京 求人 検索", "名古屋 営業"]).activations

    assert activations.shape[0] == 5 + 2  # each prompt is one token


def test_texts_without_prompt_keep_every_content_token(source: EncoderActivationSource) -> None:
    assert source.encode_batch(["東京 求人 検索", "名古屋"]).shape[0] == 4


def test_slow_tokenizer_fallback_matches_offset_masking(source: EncoderActivationSource) -> None:
    prompts = [DOCUMENT_PROMPT, QUERY_PROMPT, ""]
    texts = ["東京 求人 検索", "名古屋 営業", "開発 経理"]
    expected = source.encode_texts(prompts, texts).activations

    source.tokenizer = SlowTokenizer(source.tokenizer)
    fallback = source.encode_texts(prompts, texts).activations

    assert torch.equal(fallback, expected)


def test_truncation_limits_the_content_tokens(source: EncoderActivationSource) -> None:
    long_text = " ".join(["東京"] * 100)
    activations = source.encode_batch(long_text, prompt=DOCUMENT_PROMPT)

    assert activations.shape[0] == source.max_seq_length - 3  # [CLS], prompt token and [SEP]


def test_empty_texts_yield_no_rows_and_are_skipped_by_the_stream(source: EncoderActivationSource) -> None:
    assert source.encode_batch([""], prompt=DOCUMENT_PROMPT).shape == (0, HIDDEN_SIZE)
    assert list(source.stream([(DOCUMENT_PROMPT, "")])) == []


def test_layer_index_selects_a_hidden_state(tiny_model_dir: Path) -> None:
    last = EncoderActivationSource.from_pretrained(str(tiny_model_dir), device="cpu")
    final_layer = EncoderActivationSource.from_pretrained(str(tiny_model_dir), layer=-1, device="cpu")
    embeddings = EncoderActivationSource.from_pretrained(str(tiny_model_dir), layer=0, device="cpu")
    texts = ["東京 求人 検索"]

    assert torch.allclose(
        final_layer.encode_batch(texts, prompt=DOCUMENT_PROMPT),
        last.encode_batch(texts, prompt=DOCUMENT_PROMPT),
        atol=1e-6,
    )
    assert not torch.allclose(
        embeddings.encode_batch(texts, prompt=DOCUMENT_PROMPT),
        last.encode_batch(texts, prompt=DOCUMENT_PROMPT),
        atol=1e-3,
    )


def test_mismatched_prompts_and_texts_are_rejected(source: EncoderActivationSource) -> None:
    with pytest.raises(ValueError):
        source.encode_texts([DOCUMENT_PROMPT], ["a", "b"])
