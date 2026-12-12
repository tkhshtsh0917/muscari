"""Gradients through the SAE head, other activations, and training with the SAE frozen."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows, module_at

from muscari import load_sae
from muscari.sae import save_sae

if TYPE_CHECKING:
    from sentence_transformers.sparse_encoder import SparseEncoder

    from muscari import ExportedSAE


pytest.importorskip("sentence_transformers")

from support_heads_sae import dense_reference, features_for

from muscari.heads import SAEPooling, build_sparse_encoder  # noqa: E402


def word_embeddings(model: SparseEncoder) -> torch.Tensor:
    """The word embeddings of the encoder under ``model``."""
    embedding = model[0].get_submodule("model.embeddings.word_embeddings")
    assert isinstance(embedding, torch.nn.Embedding)
    return embedding.weight


@pytest.mark.parametrize("trainable", [False, True])
def test_gradients_match_the_dense_computation(trainable: bool) -> None:
    torch.manual_seed(42)
    head = SAEPooling(8, 64, k=4, special_token_ids=[0], trainable=trainable, chunk_size=3)
    torch.nn.init.normal_(head.encoder_weight)
    torch.nn.init.normal_(head.encoder_bias)
    states = torch.randn(3, 5, 8, requires_grad=True)
    input_ids = torch.tensor([[0, 5, 6, 7, 8], [0, 5, 6, 1, 1], [0, 5, 6, 7, 1]])
    attention = (input_ids != 1).long()
    keep = attention.bool() & (input_ids != 0)
    target = torch.randn(3, 64)

    loss = (head(features_for(states, input_ids, attention))["sentence_embedding"] * target).sum()
    grads = torch.autograd.grad(loss, [states, *(p for p in head.parameters() if p.requires_grad)])

    weight = head.encoder_weight.detach().clone().requires_grad_(True)
    bias = head.encoder_bias.detach().clone().requires_grad_(True)
    reference_states = states.detach().clone().requires_grad_(True)
    reference = (dense_reference(reference_states, keep, weight, bias, 4) * target).sum()
    expected = torch.autograd.grad(reference, [reference_states, weight, bias])

    assert loss.item() == pytest.approx(reference.item(), rel=1e-5)
    assert len(grads) == (3 if trainable else 1)
    for got, want in zip(grads, expected, strict=False):
        assert torch.allclose(got, want, atol=1e-5)
    assert [p.requires_grad for p in head.parameters()] == [trainable, trainable]


def test_a_jumprelu_sae_keeps_what_exceeds_its_thresholds(tmp_path: Path) -> None:
    torch.manual_seed(42)
    sae = load_sae(
        save_sae(
            tmp_path,
            encoder_weight=torch.randn(16, 8),
            encoder_bias=torch.randn(16),
            decoder_weight=torch.randn(8, 16),
            decoder_bias=torch.zeros(8),
            threshold=torch.rand(16),
            config={"activation": "jumprelu"},
        )
    )
    head = SAEPooling.from_sae(sae, special_token_ids=[0])
    states = torch.randn(2, 4, 8)
    input_ids = torch.tensor([[0, 5, 6, 7], [0, 5, 1, 1]])
    attention = (input_ids != 1).long()

    pooled = head(features_for(states, input_ids, attention))["sentence_embedding"]

    assert (head.activation, head.k) == ("jumprelu", None)
    for row, text_states, kept in ((0, states[0], [1, 2, 3]), (1, states[1], [1])):
        expected = torch.log1p(sae.encode(text_states[kept])).amax(dim=0)
        assert torch.allclose(pooled[row], expected, atol=1e-6)


def test_training_updates_the_encoder_and_leaves_the_sae_frozen(
    tiny_model_dir: Path, random_sae: ExportedSAE, tmp_path: Path
) -> None:
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from sentence_transformers.sparse_encoder import SparseEncoderTrainer, SparseEncoderTrainingArguments
    from sentence_transformers.sparse_encoder.losses import SparseMultipleNegativesRankingLoss, SpladeLoss

    model = build_sparse_encoder(
        random_sae, str(tiny_model_dir), prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}, device="cpu"
    )
    rows = make_rows(32)
    train = datasets.Dataset.from_dict(
        {"anchor": [str(row["anc"]) for row in rows], "positive": [str(row["pos"]) for row in rows]}
    )
    loss = SpladeLoss(
        model,
        SparseMultipleNegativesRankingLoss(model),
        document_regularizer_weight=1e-3,
        query_regularizer_weight=1e-3,
    )
    head = module_at(model, 1, SAEPooling)
    sae_before = head.encoder_weight.clone()
    encoder_before = F.normalize(word_embeddings(model).detach().clone(), dim=-1)

    trainer = SparseEncoderTrainer(
        model=model,
        args=SparseEncoderTrainingArguments(
            output_dir=str(tmp_path / "out"),
            max_steps=3,
            per_device_train_batch_size=8,
            learning_rate=1e-3,
            prompts={"anchor": QUERY_PROMPT, "positive": DOCUMENT_PROMPT},
            report_to="none",
            save_strategy="no",
            use_cpu=True,
        ),
        train_dataset=train,
        loss=loss,
    )
    trainer.train()

    encoder_after = F.normalize(word_embeddings(model).detach(), dim=-1)
    assert trainer.state.global_step == 3
    assert torch.equal(head.encoder_weight, sae_before)
    assert not torch.allclose(encoder_after, encoder_before)
