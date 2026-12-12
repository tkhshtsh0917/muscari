"""The SAE head's load-balance term and its gate per latent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import HIDDEN_SIZE, module_at

if TYPE_CHECKING:
    from muscari import ExportedSAE


pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from support_heads_sae import SPECIAL, TEXTS, features_for

from muscari.heads import SAEPooling, build_sparse_encoder  # noqa: E402


def test_the_load_balance_term_measures_how_unevenly_tokens_use_the_latents(random_sae: ExportedSAE) -> None:
    """Collected only on request; equal to the plain formula; its gradient reaches the token states."""
    torch.manual_seed(0)
    states = torch.randn(2, 5, HIDDEN_SIZE, requires_grad=True)
    input_ids = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 9, 3, 0]])
    attention = (input_ids != 0).long()
    keep = attention.bool() & ~torch.isin(input_ids, torch.tensor(SPECIAL))
    head = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, chunk_size=2).train()

    plain = head(features_for(states, input_ids, attention))["sentence_embedding"]
    head.balance_terms = []
    collected = head(features_for(states, input_ids, attention))["sentence_embedding"]
    (term,) = head.balance_terms

    pre = states[keep] @ random_sae.encoder_weight.T + random_sae.encoder_bias
    usage = torch.bincount(pre.topk(4, dim=-1).indices.reshape(-1), minlength=96).float()
    expected = 96 * (usage / usage.sum() * pre.softmax(dim=-1).mean(dim=0)).sum()
    assert torch.equal(plain, collected) and term.item() == pytest.approx(expected.item(), rel=1e-5)
    (gradient,) = torch.autograd.grad(term, states)
    assert gradient[keep].abs().sum() > 0 and gradient[~keep].abs().sum() == 0

    # Evaluation and passes without a gradient add nothing.
    with torch.no_grad():
        head(features_for(states, input_ids, attention))
    head.eval()(features_for(states, input_ids, attention))
    assert len(head.balance_terms) == 1


def test_a_latent_gate_scales_the_pooled_weights_and_is_saved(
    tiny_model_dir: Path, random_sae: ExportedSAE, tmp_path: Path
) -> None:
    states = torch.randn(2, 5, HIDDEN_SIZE)
    input_ids = torch.tensor([[2, 5, 6, 7, 3], [2, 8, 9, 3, 0]])
    attention = (input_ids != 0).long()
    plain = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL)
    gated = SAEPooling.from_sae(random_sae, special_token_ids=SPECIAL, latent_gate=True)
    reference = plain(features_for(states, input_ids, attention))["sentence_embedding"]

    gate = gated.gate
    assert plain.gate is None and gate is not None and gate.requires_grad and not gated.encoder_weight.requires_grad
    assert torch.equal(gated(features_for(states, input_ids, attention))["sentence_embedding"], reference)
    with torch.no_grad():
        gate[:48] = -1.0  # a factor below zero switches the latent off
        gate[48:] = 2.0
    output = gated(features_for(states, input_ids, attention))["sentence_embedding"]
    assert torch.equal(output[:, :48], torch.zeros(2, 48)) and torch.allclose(output[:, 48:], 2 * reference[:, 48:])

    model = build_sparse_encoder(random_sae, str(tiny_model_dir), head_kwargs={"latent_gate": True}, device="cpu")
    with torch.no_grad():
        model_gate = module_at(model, 1, SAEPooling).gate
        assert model_gate is not None
        model_gate[::2] = 0.5
    model.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    loaded_head = module_at(loaded, 1, SAEPooling)
    assert loaded_head.latent_gate and loaded_head.gate is not None and torch.equal(loaded_head.gate, model_gate)
    assert torch.equal(
        loaded.encode_document(TEXTS, convert_to_sparse_tensor=False),
        model.encode_document(TEXTS, convert_to_sparse_tensor=False),
    )
