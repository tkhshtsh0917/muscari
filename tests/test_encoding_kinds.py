"""Prompts, labels and kinds of text in the activation source."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tiny import COLUMNS, DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, make_rows

from muscari import EncoderActivationSource, iter_texts


def test_encode_texts_reports_tokens_per_text_and_counts_by_prompt(source: EncoderActivationSource) -> None:
    prompts = [DOCUMENT_PROMPT, QUERY_PROMPT, DOCUMENT_PROMPT, DOCUMENT_PROMPT]
    texts = ["東京 求人 検索", "名古屋 営業", "", "開発"]

    batch = source.encode_texts(prompts, texts)
    vocabulary = source.tokenizer.get_vocab()

    assert batch.tokens_per_text.tolist() == [3, 2, 0, 1]
    assert batch.activations.shape[0] == 6
    assert batch.token_ids.tolist() == [vocabulary[word] for word in "東京 求人 検索 名古屋 営業 開発".split()]
    assert dict(source.tokens_by_kind) == {DOCUMENT_PROMPT: 4, QUERY_PROMPT: 2}
    assert source.encode_seconds > 0

    source.reset_counters()
    assert (source.texts_seen, source.tokens_seen, dict(source.tokens_by_kind), source.encode_seconds) == (
        0,
        0,
        {},
        0.0,
    )


def test_labels_stand_for_their_prompt_and_split_the_counts(
    tiny_model_dir: Path, source: EncoderActivationSource
) -> None:
    labelled = EncoderActivationSource.from_pretrained(
        str(tiny_model_dir),
        device="cpu",
        prompts={"query": QUERY_PROMPT, "title": DOCUMENT_PROMPT, "body": DOCUMENT_PROMPT},
    )
    texts = ["東京 求人", "名古屋 営業 経理", "在宅 勤務"]

    batch = labelled.encode_texts(["query", "title", "body"], texts)
    expected = source.encode_texts([QUERY_PROMPT, DOCUMENT_PROMPT, DOCUMENT_PROMPT], texts)

    assert torch.equal(batch.activations, expected.activations)
    assert batch.tokens_per_text.tolist() == [2, 3, 2]  # the prompt tokens are still dropped
    assert dict(labelled.tokens_by_kind) == {"query": 2, "title": 3, "body": 2}
    collected = labelled.collect_texts(zip(["title", "query"], texts, strict=False), 100)
    assert sorted(text.kind for text in collected) == ["query", "title"]


def test_an_unlisted_kind_is_its_own_prompt(tiny_model_dir: Path, source: EncoderActivationSource) -> None:
    labelled = EncoderActivationSource.from_pretrained(str(tiny_model_dir), device="cpu", prompts={"query": ""})

    assert torch.equal(
        labelled.encode_texts([DOCUMENT_PROMPT, "query"], ["東京 求人", "名古屋"]).activations,
        source.encode_texts([DOCUMENT_PROMPT, ""], ["東京 求人", "名古屋"]).activations,
    )


def test_collect_by_kind_groups_activations_and_respects_the_cap(source: EncoderActivationSource) -> None:
    texts = list(iter_texts(make_rows(20), COLUMNS))
    queries = sum(len(text.split()) for prompt, text in texts if prompt == QUERY_PROMPT)
    documents = sum(len(text.split()) for prompt, text in texts if prompt == DOCUMENT_PROMPT)

    everything = source.collect_by_kind(texts, 10**9)
    capped = source.collect_by_kind(texts, 150)

    assert {prompt: group.shape[0] for prompt, group in everything.items()} == {
        QUERY_PROMPT: queries,
        DOCUMENT_PROMPT: documents,
    }
    assert sum(group.shape[0] for group in capped.values()) == 150
    assert all(group.shape[1] == HIDDEN_SIZE and group.device.type == "cpu" for group in capped.values())


def test_grouped_activations_belong_to_their_prompt(source: EncoderActivationSource) -> None:
    texts = [(QUERY_PROMPT, "東京 求人"), (DOCUMENT_PROMPT, "名古屋 営業 開発"), (QUERY_PROMPT, "経理")]

    groups = source.collect_by_kind(texts, 100)
    expected_queries = torch.cat([source.encode_batch(text, prompt=QUERY_PROMPT) for text in ("経理", "東京 求人")])

    assert torch.allclose(groups[QUERY_PROMPT], expected_queries, atol=1e-5)  # the pool is sorted by length
    assert torch.allclose(
        groups[DOCUMENT_PROMPT], source.encode_batch("名古屋 営業 開発", prompt=DOCUMENT_PROMPT), atol=1e-5
    )


def test_encode_batch_takes_prompts_as_sentence_transformers_does(
    tiny_model_dir: Path, source: EncoderActivationSource
) -> None:
    named = EncoderActivationSource.from_pretrained(
        str(tiny_model_dir), device="cpu", prompts={"query": QUERY_PROMPT, "document": ""}
    )
    texts = ["東京 求人", "名古屋 営業 開発"]

    by_name = named.encode_batch(texts, prompt_name="query")
    by_text = source.encode_batch(texts, prompt=QUERY_PROMPT)
    overridden = named.encode_batch(texts, prompt_name="query", prompt=DOCUMENT_PROMPT)

    assert torch.equal(by_name, by_text)
    assert torch.equal(overridden, source.encode_batch(texts, prompt=DOCUMENT_PROMPT))
    assert torch.equal(named.encode_batch(texts, prompt_name="document"), source.encode_batch(texts))
    assert dict(named.tokens_by_kind) == {"query": 5, DOCUMENT_PROMPT: 5, "document": 5}


def test_an_unknown_prompt_name_is_rejected(tiny_model_dir: Path) -> None:
    named = EncoderActivationSource.from_pretrained(str(tiny_model_dir), device="cpu", prompts={"query": QUERY_PROMPT})

    with pytest.raises(ValueError, match="'document' is not one of the prompts"):
        named.encode_batch(["名古屋"], prompt_name="document")


def test_the_prompt_arguments_are_keyword_only(source: EncoderActivationSource) -> None:
    with pytest.raises(TypeError):
        source.encode_batch([DOCUMENT_PROMPT], ["名古屋"])  # type: ignore[call-arg, arg-type]  # the call under test
