"""Decoder language models: inner layers, bidirectional attention and an SAE of an inner layer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tiny import HIDDEN_SIZE, module_at
from transformers import AutoModel

from muscari import TopKSAE, load_sae, save_topk_sae

pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from support_heads_decoder import TEXTS, layer_count, states

from muscari.heads import DecoderTransformer, build_sparse_encoder  # noqa: E402


def test_an_inner_layer_is_returned_before_the_final_norm_and_the_rest_is_dropped(
    decoder_dir: Path, tmp_path: Path
) -> None:
    full = DecoderTransformer(str(decoder_dir))
    inner = DecoderTransformer(str(decoder_dir), state_layer=2)
    final_states, features = states(full, TEXTS)
    inner_states, _ = states(inner, TEXTS)
    with torch.no_grad():
        reference = AutoModel.from_pretrained(str(decoder_dir))(
            input_ids=features["input_ids"], attention_mask=features["attention_mask"], output_hidden_states=True
        )

    assert torch.allclose(final_states, reference.last_hidden_state, atol=1e-6)
    assert torch.allclose(inner_states, reference.hidden_states[2], atol=1e-6)
    assert layer_count(inner) == 2 and inner.model.config.num_hidden_layers == 2

    inner.save(str(tmp_path / "saved"))
    loaded = DecoderTransformer.load(str(tmp_path / "saved"))
    assert (loaded.state_layer, loaded.bidirectional, layer_count(loaded)) == (2, False, 2)
    assert torch.allclose(states(loaded, TEXTS)[0], inner_states, atol=1e-6)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="state_layer"):
            DecoderTransformer(str(decoder_dir), state_layer=bad)


def test_bidirectional_attention_lets_early_tokens_see_later_ones_and_ignores_padding(decoder_dir: Path) -> None:
    causal = DecoderTransformer(str(decoder_dir), state_layer=3)
    both = DecoderTransformer(str(decoder_dir), state_layer=3, bidirectional=True)
    changed = [TEXTS[0].rsplit(" ", 1)[0] + " 経理", TEXTS[1]]  # only the last word of the first text differs

    causal_states, features = states(causal, TEXTS)
    both_states, _ = states(both, TEXTS)
    first = slice(0, 3)  # the start token and the first two words of the first text

    assert torch.allclose(states(causal, changed)[0][0, first], causal_states[0, first], atol=1e-6)
    assert not torch.allclose(states(both, changed)[0][0, first], both_states[0, first], atol=1e-4)
    # A padded row equals the same text encoded alone.
    kept = features["attention_mask"][1].bool()
    assert not kept.all()
    assert torch.allclose(both_states[1][kept], states(both, TEXTS[1:])[0][0], atol=1e-5)


def test_an_sae_of_an_inner_layer_gives_a_retriever_that_reloads(decoder_dir: Path, tmp_path: Path) -> None:
    torch.manual_seed(42)
    sae = load_sae(save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"layer": 2, "max_seq_length": 32}))

    model = build_sparse_encoder(sae, str(decoder_dir), bidirectional=True, device="cpu")
    vectors = model.encode_document(TEXTS, convert_to_sparse_tensor=False)

    inner, features = states(DecoderTransformer(str(decoder_dir), state_layer=2, bidirectional=True), TEXTS)
    content = features["attention_mask"].bool() & (features["input_ids"] != model.tokenizer.bos_token_id)
    expected = torch.log1p(sae.encode(inner)).masked_fill(~content.unsqueeze(-1), 0.0).amax(dim=1)
    assert isinstance(model[0], DecoderTransformer) and (model[0].state_layer, model[0].bidirectional) == (2, True)
    assert vectors.shape == (2, 96) and torch.allclose(vectors, expected, atol=1e-5)

    model.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert layer_count(module_at(loaded, 0, DecoderTransformer)) == 2
    assert torch.allclose(loaded.encode_document(TEXTS, convert_to_sparse_tensor=False), vectors, atol=1e-6)


def test_an_inner_layer_of_an_encoder_works_the_same_way(tiny_model_dir: Path) -> None:
    inner = DecoderTransformer(str(tiny_model_dir), state_layer=1)
    inner_states, features = states(inner, TEXTS)
    with torch.no_grad():
        reference = AutoModel.from_pretrained(str(tiny_model_dir))(
            input_ids=features["input_ids"], attention_mask=features["attention_mask"], output_hidden_states=True
        )

    assert torch.allclose(inner_states, reference.hidden_states[1], atol=1e-6)
