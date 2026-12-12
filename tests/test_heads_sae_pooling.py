"""The SAE head pools content tokens as the probe does, whatever the padding."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, perfect_sae

from muscari.analysis.probe import pool_texts

if TYPE_CHECKING:
    from muscari import EncoderActivationSource, ExportedSAE


pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from support_heads_sae import SPECIAL, TEXTS, dense_reference, features_for

from muscari.heads import SAEPooling, build_sparse_encoder  # noqa: E402

UNKNOWN_WORDS = "未知語 東京 知らない言葉"


def test_encoding_matches_the_probe_pooling(
    tiny_model_dir: Path, source: EncoderActivationSource, random_sae: ExportedSAE
) -> None:
    model = build_sparse_encoder(
        random_sae, str(tiny_model_dir), prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}, device="cpu"
    )

    texts = [*TEXTS, UNKNOWN_WORDS]  # unknown tokens are pooled, as they were when the SAE was trained
    for encode, prompt in ((model.encode_query, QUERY_PROMPT), (model.encode_document, DOCUMENT_PROMPT)):
        embeddings = encode(texts, convert_to_sparse_tensor=False)
        assert embeddings.shape == (len(texts), 96)
        for row, vector in zip(embeddings, pool_texts(source, random_sae, prompt, texts), strict=True):
            expected = torch.zeros(96)
            expected[vector.indices] = vector.values
            assert torch.allclose(row, expected, atol=1e-5)

    assert isinstance(model, SparseEncoder) and model.get_embedding_dimension() == 96
    assert model.max_seq_length == 32 and model.similarity_fn_name == "dot"
    assert model[1].special_token_ids == SPECIAL  # taken from the tokenizer


def test_a_prompt_whose_last_token_joins_the_text_is_cut_where_the_sae_saw_it(
    tmp_path: Path, random_sae: ExportedSAE
) -> None:
    """A space at the end of a prompt is a token of its own, but in front of a text it is part of the first word."""
    from tiny import build_tiny_encoder

    from muscari import EncoderActivationSource

    encoder = build_tiny_encoder(tmp_path / "encoder", spaces_in_words=True)
    source = EncoderActivationSource.from_pretrained(str(encoder), text_batch_size=8, max_seq_length=32, device="cpu")
    model = build_sparse_encoder(
        random_sae, str(encoder), prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}, device="cpu"
    )
    tokens = model.tokenizer
    assert tokens.tokenize(QUERY_PROMPT) == ["検索クエリ:", "▁"]
    assert tokens.tokenize(QUERY_PROMPT + "東京 求人") == ["検索クエリ:", "▁東京", "▁求人"]

    for encode, prompt in ((model.encode_query, QUERY_PROMPT), (model.encode_document, DOCUMENT_PROMPT)):
        embeddings = encode(TEXTS, convert_to_sparse_tensor=False)
        for row, vector in zip(embeddings, pool_texts(source, random_sae, prompt, TEXTS), strict=True):
            expected = torch.zeros(96)
            expected[vector.indices] = vector.values
            assert torch.allclose(row, expected, atol=1e-5)

    # A text of one word is that first word: cut at the prompt's own length, nothing of it would be left.
    assert bool((model.encode_query(["給与"], convert_to_sparse_tensor=False) > 0).any())

    # A prompt the model does not list is cut at the length Sentence Transformers reports.
    unlisted = model.encode(TEXTS, prompt="営業 ", convert_to_sparse_tensor=False)
    assert not bool((unlisted[3] > 0).any()) and bool((unlisted[0] > 0).any())


def test_special_prompt_and_padded_positions_are_not_pooled() -> None:
    torch.manual_seed(42)
    head = SAEPooling(8, 32, k=3, special_token_ids=[0, 9])
    torch.nn.init.normal_(head.encoder_weight)
    states = torch.randn(2, 6, 8)
    input_ids = torch.tensor([[0, 5, 6, 7, 9, 1], [0, 5, 7, 9, 1, 1]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])

    pooled = head(features_for(states, input_ids, attention, prompt_length=2))["sentence_embedding"]

    # Position 0 is special, position 1 is the prompt; the first text keeps 2 and 3, the second only 2.
    keep = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    assert torch.allclose(pooled, dense_reference(states, keep, head.encoder_weight, head.encoder_bias, 3), atol=1e-6)
    assert (pooled[1] > 0).sum() <= 3

    with_prompt = SAEPooling(8, 32, k=3, special_token_ids=[0, 9], include_prompt=True)
    with_prompt.load_state_dict(head.state_dict())
    keep[:, 1] = True
    pooled = with_prompt(features_for(states, input_ids, attention, prompt_length=2))["sentence_embedding"]
    assert torch.allclose(pooled, dense_reference(states, keep, head.encoder_weight, head.encoder_bias, 3), atol=1e-6)


def test_left_padding_and_a_tensor_prompt_length_are_handled() -> None:
    torch.manual_seed(42)
    head = SAEPooling(8, 32, k=3, special_token_ids=[0])
    torch.nn.init.normal_(head.encoder_weight)
    states = torch.randn(1, 5, 8)
    input_ids = torch.tensor([[1, 1, 0, 5, 6]])
    attention = torch.tensor([[0, 0, 1, 1, 1]])

    pooled = head(features_for(states, input_ids, attention, prompt_length=torch.tensor([2])))["sentence_embedding"]

    keep = torch.tensor([[0, 0, 0, 0, 1]], dtype=torch.bool)  # the special token and one prompt token go
    assert torch.allclose(pooled, dense_reference(states, keep, head.encoder_weight, head.encoder_bias, 3), atol=1e-6)


def test_an_unpadded_batch_gives_the_same_vectors_as_a_padded_one() -> None:
    torch.manual_seed(42)
    head = SAEPooling(8, 32, k=3, special_token_ids=[0, 9], chunk_size=2)
    torch.nn.init.normal_(head.encoder_weight)
    states = torch.randn(2, 5, 8)
    input_ids = torch.tensor([[0, 5, 6, 7, 9], [0, 5, 9, 1, 1]])
    attention = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    padded = head(features_for(states, input_ids, attention, prompt_length=1))["sentence_embedding"]

    flat = {
        "token_embeddings": torch.cat([states[0], states[1, :3]]).unsqueeze(0),
        "input_ids": torch.cat([input_ids[0], input_ids[1, :3]]).unsqueeze(0),
        "cu_seq_lens_q": torch.tensor([0, 5, 8]),
        "prompt_length": 1,
    }
    assert torch.allclose(head(flat)["sentence_embedding"], padded, atol=1e-6)


def test_masked_latents_are_always_zero(random_sae: ExportedSAE) -> None:
    states = torch.randn(1, 6, HIDDEN_SIZE)
    features = features_for(states, torch.arange(4, 10).unsqueeze(0), torch.ones(1, 6, dtype=torch.long))
    plain = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL)(dict(features))["sentence_embedding"]
    active = plain[0].nonzero().flatten().tolist()

    masked = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, masked_latents=active[:2])
    pooled = masked(dict(features))["sentence_embedding"]

    assert (pooled[0, active[:2]] == 0).all()
    assert torch.equal(pooled[0, active[2:]], plain[0, active[2:]])

    for outside in ([random_sae.num_latents], [-1]):
        with pytest.raises(ValueError, match="masked_latents"):
            SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, masked_latents=outside)


@pytest.mark.parametrize("activation", ["topk", "jumprelu"])
def test_a_head_cast_to_half_precision_pools_like_the_float32_one(activation: str) -> None:
    """``model.half()`` casts the head's weights too; the states stay float32 inside the head."""
    torch.manual_seed(7)
    states = torch.randn(2, 6, HIDDEN_SIZE)
    features = features_for(states, torch.arange(4, 16).reshape(2, 6), torch.ones(2, 6, dtype=torch.long))

    head = SAEPooling(HIDDEN_SIZE, 96, k=4, activation=activation, special_token_ids=SPECIAL)
    with torch.no_grad():
        head.encoder_weight.normal_()
        head.encoder_bias.normal_(std=0.1)
        if head.threshold is not None:
            head.threshold.fill_(8.0)

    for dtype in (torch.bfloat16, torch.float16):
        cast = copy.deepcopy(head).to(dtype)
        rounded = copy.deepcopy(cast).float()
        ids, attended = features["input_ids"], features["attention_mask"]

        pooled = cast(features_for(states.to(dtype), ids, attended))["sentence_embedding"]
        expected = rounded(features_for(states.to(dtype).float(), ids, attended))["sentence_embedding"]

        assert pooled.dtype == torch.float32 and bool((pooled > 0).any())
        assert torch.equal(pooled, expected)


def test_a_perfect_sae_makes_related_texts_overlap(tiny_model_dir: Path, tmp_path: Path) -> None:
    model = build_sparse_encoder(perfect_sae(tmp_path), str(tiny_model_dir), device="cpu")
    embeddings = model.encode(["東京 求人 検索", "東京 求人 検索", "残業 休日"], convert_to_sparse_tensor=False)

    scores = model.similarity(embeddings, embeddings)
    assert scores[0, 1] == pytest.approx(scores[0, 0].item()) and scores[0, 1] > scores[0, 2]
