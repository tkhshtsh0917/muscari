"""Settings of the SAE head: saving, validation, saturation, the per-token limit and state scaling."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, module_at

from muscari import TopKSAE, load_sae, save_topk_sae

if TYPE_CHECKING:
    from muscari import ExportedSAE


pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from support_heads_sae import SPECIAL, TEXTS, dense_reference, features_for

from muscari.heads import SAEPooling, build_sparse_encoder  # noqa: E402


def test_a_saved_model_loads_with_the_same_head(tiny_model_dir: Path, random_sae: ExportedSAE, tmp_path: Path) -> None:
    model = build_sparse_encoder(
        random_sae,
        str(tiny_model_dir),
        prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT},
        head_kwargs={"masked_latents": [5, 3]},
        device="cpu",
    )
    model.save(str(tmp_path / "model"))

    # The head lives outside the sentence_transformers namespace, so loading has to be allowed.
    with pytest.raises(ValueError, match="trust_remote_code"):
        SparseEncoder(str(tmp_path / "model"), device="cpu")
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)

    head, loaded_head = module_at(model, 1, SAEPooling), module_at(loaded, 1, SAEPooling)
    assert loaded_head.get_config_dict() == head.get_config_dict()
    assert loaded_head.masked_latents == [3, 5] and not loaded_head.encoder_weight.requires_grad
    assert torch.equal(loaded_head.encoder_weight, head.encoder_weight)
    assert torch.equal(
        loaded.encode_query(TEXTS, convert_to_sparse_tensor=False),
        model.encode_query(TEXTS, convert_to_sparse_tensor=False),
    )


def test_invalid_heads_are_rejected(random_sae: ExportedSAE, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="activation"):
        SAEPooling(8, 16, k=2, activation="relu")
    with pytest.raises(ValueError, match="needs k"):
        SAEPooling(8, 16)
    with pytest.raises(ValueError, match="needs k"):
        SAEPooling(8, 16, k=17)
    with pytest.raises(RuntimeError, match="special tokens"):
        SAEPooling(8, 16, k=2)(features_for(torch.zeros(1, 2, 8), torch.zeros(1, 2), torch.ones(1, 2)))

    embeddings = load_sae(save_topk_sae(tmp_path / "embeddings", TopKSAE(HIDDEN_SIZE, 16, 2), {"layer": 0}))
    with pytest.raises(ValueError, match="last_hidden_state"):
        build_sparse_encoder(embeddings, "unused")
    with pytest.raises(ValueError, match="model_name_or_path"):
        build_sparse_encoder(random_sae)


def test_the_saturation_and_the_per_token_limit_are_settings_of_the_head(
    tiny_model_dir: Path, random_sae: ExportedSAE, tmp_path: Path
) -> None:
    """Without ``log1p`` the head emits the raw activations; ``k`` may differ from the SAE's own."""
    states = torch.randn(2, 5, HIDDEN_SIZE)
    input_ids = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 9, 3, 0]])
    attention = (input_ids != 0).long()
    keep = attention.bool() & ~torch.isin(input_ids, torch.tensor(SPECIAL))
    weight, bias = random_sae.encoder_weight, random_sae.encoder_bias

    saturated = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL)
    raw = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, saturation="none")
    narrow = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, k=2)
    outputs = [
        head(features_for(states, input_ids, attention))["sentence_embedding"] for head in (saturated, raw, narrow)
    ]

    assert torch.allclose(outputs[0], dense_reference(states, keep, weight, bias, 4), atol=1e-6)
    assert torch.allclose(outputs[1], torch.expm1(outputs[0]), atol=1e-5)  # log1p undone
    assert torch.allclose(outputs[2], dense_reference(states, keep, weight, bias, 2), atol=1e-6)
    assert (raw.saturation, narrow.k, saturated.k) == ("none", 2, 4)

    model = build_sparse_encoder(
        random_sae, str(tiny_model_dir), head_kwargs={"saturation": "none", "k": 3}, device="cpu"
    )
    model.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert (loaded[1].saturation, loaded[1].k) == ("none", 3)
    assert torch.equal(
        loaded.encode_document(TEXTS, convert_to_sparse_tensor=False),
        model.encode_document(TEXTS, convert_to_sparse_tensor=False),
    )
    with pytest.raises(ValueError, match="saturation"):
        SAEPooling.from_sae(random_sae, saturation="sqrt")


def test_the_head_scales_states_like_the_sae_it_comes_from(tiny_model_dir: Path, tmp_path: Path) -> None:
    """An SAE of unit-length activations gives a head whose output ignores the length of a state."""
    torch.manual_seed(42)
    sae = TopKSAE(HIDDEN_SIZE, 64, 4)
    with torch.no_grad():
        sae.b_dec.normal_(std=0.1)
    unit = load_sae(save_topk_sae(tmp_path / "unit", sae, {"normalize_inputs": True}))
    plain = load_sae(save_topk_sae(tmp_path / "plain", sae, {}))
    states = torch.randn(2, 5, HIDDEN_SIZE)
    input_ids = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 9, 3, 0]])
    attention = (input_ids != 0).long()

    head = SAEPooling.from_sae(unit, special_token_ids=SPECIAL)
    reference = SAEPooling.from_sae(plain, special_token_ids=SPECIAL)
    output = head(features_for(states, input_ids, attention))["sentence_embedding"]

    assert head.normalize_states and not reference.normalize_states
    assert torch.allclose(output, head(features_for(7.0 * states, input_ids, attention))["sentence_embedding"])
    assert torch.allclose(
        output,
        reference(features_for(F.normalize(states, dim=-1), input_ids, attention))["sentence_embedding"],
        atol=1e-6,
    )

    model = build_sparse_encoder(unit, str(tiny_model_dir), device="cpu")
    model.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert loaded[1].normalize_states
    assert torch.equal(
        loaded.encode_document(TEXTS, convert_to_sparse_tensor=False),
        model.encode_document(TEXTS, convert_to_sparse_tensor=False),
    )
