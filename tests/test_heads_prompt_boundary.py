"""Where the heads cut a prompt: prompts set later, two tokenizers in one model, prompts the model does not list."""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, build_tiny_encoder, module_at

if TYPE_CHECKING:
    from sentence_transformers.sparse_encoder import SparseEncoder

    from muscari import ExportedSAE

pytest.importorskip("sentence_transformers")

from support_heads_sae import TEXTS  # noqa: E402

from muscari.heads import SAEPooling, build_sparse_encoder, combine_encoders, head_of  # noqa: E402

PROMPTS = {"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}


def dense(model: SparseEncoder, method: str, texts: list[str], **options: Any) -> torch.Tensor:
    return getattr(model, method)(texts, convert_to_tensor=True, convert_to_sparse_tensor=False, **options)


def pooled_per_text(model: SparseEncoder, texts: list[str], **options: Any) -> list[int]:
    """How many tokens of each text the head of ``model`` pools, in ascending order (encoding sorts the texts)."""
    seen: list[dict[str, Any]] = []
    head = module_at(model, 1, SAEPooling)
    handle = head.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    model.encode(texts, convert_to_sparse_tensor=False, **options)
    handle.remove()

    rows = head._content_tokens(seen[0])[1]
    return sorted(torch.bincount(rows, minlength=len(texts)).tolist())


@pytest.fixture(scope="module")
def spaced_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_encoder(tmp_path_factory.mktemp("spaced"), spaces_in_words=True)


def test_prompts_assigned_after_the_model_was_built_are_cut_like_prompts_given_at_the_start(
    spaced_dir: Path, random_sae: ExportedSAE
) -> None:
    given = build_sparse_encoder(random_sae, str(spaced_dir), prompts={"query": QUERY_PROMPT}, device="cpu")
    later = build_sparse_encoder(random_sae, str(spaced_dir), device="cpu")
    later.prompts = {"query": QUERY_PROMPT}

    assert torch.equal(dense(later, "encode_query", TEXTS), dense(given, "encode_query", TEXTS))
    # One word after the prompt is that word: cut at the prompt's own length, nothing of it would be left.
    assert bool((dense(later, "encode_query", ["給与"]) > 0).any())


def test_each_head_of_two_encoders_reads_the_tokenizer_of_its_own_side(
    tiny_model_dir: Path, spaced_dir: Path, random_sae: ExportedSAE
) -> None:
    query = build_sparse_encoder(random_sae, str(tiny_model_dir), prompts={"query": QUERY_PROMPT}, device="cpu")
    document = build_sparse_encoder(random_sae, str(spaced_dir), prompts={"document": DOCUMENT_PROMPT}, device="cpu")
    expected = dense(document, "encode_document", TEXTS)
    model = combine_encoders(query, document, shared_vocabulary=False)

    assert head_of(model, "document")._boundary.tokenizer is document.tokenizer
    assert head_of(model, "query")._boundary.tokenizer is query.tokenizer
    assert torch.equal(dense(model, "encode_document", TEXTS), expected)
    assert torch.equal(dense(model, "encode_query", TEXTS), dense(query, "encode_query", TEXTS))


def test_a_prompt_the_model_does_not_list_is_not_pooled_whatever_its_length(
    tiny_model_dir: Path, spaced_dir: Path, random_sae: ExportedSAE
) -> None:
    words = sorted(len(text.split()) for text in TEXTS)

    # Each prompt of this tokenizer is one token, so every prompt of one token shares the first token with them.
    plain = build_sparse_encoder(random_sae, str(tiny_model_dir), device="cpu")
    plain.prompts = dict(PROMPTS)
    assert pooled_per_text(plain, TEXTS, prompt="営業 ") == words
    assert pooled_per_text(plain, TEXTS, prompt=QUERY_PROMPT) == words

    # Here the listed prompts end in a token for their space. Another prompt of as many tokens ends in a
    # word, which the first word of the text joins: that token is not one that begins with the space,
    # so it stays with the prompt, where Sentence Transformers counts it.
    spaced = build_sparse_encoder(random_sae, str(spaced_dir), device="cpu")
    spaced.prompts = dict(PROMPTS)
    assert spaced.tokenizer.tokenize("検索クエリ: 営業") == ["検索クエリ:", "▁営業"]
    assert pooled_per_text(spaced, TEXTS, prompt="検索クエリ: 営業") == [count - 1 for count in words]
    assert pooled_per_text(spaced, TEXTS, prompt=QUERY_PROMPT) == words


def test_a_copy_of_the_model_keeps_cutting_the_prompt(spaced_dir: Path, random_sae: ExportedSAE) -> None:
    model = build_sparse_encoder(random_sae, str(spaced_dir), prompts={"query": QUERY_PROMPT}, device="cpu")
    expected = dense(model, "encode_query", TEXTS)

    assert torch.equal(dense(copy.deepcopy(model), "encode_query", TEXTS), expected)
    assert torch.equal(dense(pickle.loads(pickle.dumps(model)), "encode_query", TEXTS), expected)
    # The copy of a head alone has no model to ask; it keeps the prompts of the moment it was copied.
    assert pickle.loads(pickle.dumps(model[1]))._boundary.prompts()["query"] == QUERY_PROMPT
