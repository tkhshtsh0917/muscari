"""Hardware checks for CUDA and Apple MPS: activations, statistics, pooling and the head."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from support_accelerators import ACCELERATORS
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, grad_of, make_rows, perfect_sae

from muscari import (
    EncodedText,
    EncoderActivationSource,
    TopKSAE,
    evaluate_texts,
    latent_statistics,
    load_sae,
    save_topk_sae,
)

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not ACCELERATORS, reason="neither CUDA nor MPS is available"),
]


def test_activations_match_the_cpu(tiny_model_dir: Path, device: str) -> None:
    batch = ([DOCUMENT_PROMPT, QUERY_PROMPT], ["東京 求人 検索", "名古屋 営業"])
    on_cpu = EncoderActivationSource.from_pretrained(str(tiny_model_dir), device="cpu").encode_texts(*batch).activations
    accelerated = (
        EncoderActivationSource.from_pretrained(str(tiny_model_dir), device=device).encode_texts(*batch).activations
    )

    assert accelerated.device.type == device
    assert torch.allclose(accelerated.cpu(), on_cpu, atol=1e-4)


def test_text_and_latent_statistics_match_the_cpu(tmp_path: Path, device: str) -> None:
    torch.manual_seed(42)
    out = save_topk_sae(tmp_path, TopKSAE(16, 64, 4), {})
    texts = [
        EncodedText(prompt, torch.randn(length, 16), torch.randint(50, (length,)))
        for prompt, length in ((QUERY_PROMPT, 3), (DOCUMENT_PROMPT, 40), (QUERY_PROMPT, 1), (DOCUMENT_PROMPT, 25))
    ]
    on_cpu, accelerated = load_sae(out, "cpu"), load_sae(out, device)

    assert evaluate_texts(accelerated, texts, batch_tokens=32) == evaluate_texts(on_cpu, texts, batch_tokens=32)
    for fast, exact in zip(latent_statistics(accelerated, texts), latent_statistics(on_cpu, texts), strict=True):
        assert fast.pop("mean_activation") == pytest.approx(exact.pop("mean_activation"), rel=1e-4)
        assert fast == exact


def test_pooled_vectors_and_embeddings_match_the_cpu(tiny_model_dir: Path, tmp_path: Path, device: str) -> None:
    from muscari.analysis.probe import pool_texts

    torch.manual_seed(42)
    out = save_topk_sae(tmp_path, TopKSAE(HIDDEN_SIZE, 96, 4), {})
    texts = [str(row["pos"]) for row in make_rows(6)]
    results = {}

    for name in ("cpu", device):
        source = EncoderActivationSource.from_pretrained(str(tiny_model_dir), text_batch_size=4, device=name)
        results[name] = pool_texts(source, load_sae(out, name), DOCUMENT_PROMPT, texts, chunk_size=16)

    for fast, exact in zip(results[device], results["cpu"], strict=True):
        assert torch.equal(fast.indices, exact.indices)
        assert torch.allclose(fast.values, exact.values, atol=1e-4)
        assert torch.allclose(fast.embeddings, exact.embeddings, atol=1e-4)


def test_masked_lm_loss_recovered_matches_the_cpu(tiny_mlm_dir: Path, tmp_path: Path, device: str) -> None:
    from muscari.analysis.mlm import load_masked_lm, mlm_loss_recovered

    texts = [(DOCUMENT_PROMPT, str(row["pos"])) for row in make_rows(8)]
    results = {}

    for name in ("cpu", device):
        source = EncoderActivationSource.from_pretrained(str(tiny_mlm_dir), max_seq_length=32, device=name)
        sae = perfect_sae(tmp_path / name).to(name)
        results[name] = mlm_loss_recovered(sae, load_masked_lm(str(tiny_mlm_dir)), source, texts, mask_probability=0.3)

    assert results[device]["masked_tokens"] == results["cpu"]["masked_tokens"]
    for key in ("loss_clean", "loss_spliced", "loss_mean"):
        assert results[device][key] == pytest.approx(results["cpu"][key], rel=1e-4)


def test_retrieval_head_matches_the_cpu(device: str) -> None:
    pytest.importorskip("sentence_transformers")
    from muscari.heads import SAEPooling

    torch.manual_seed(42)
    reference = SAEPooling(16, 128, k=4, special_token_ids=[0], trainable=True, chunk_size=5)
    torch.nn.init.normal_(reference.encoder_weight)
    states = torch.randn(3, 6, 16)
    input_ids = torch.tensor([[0, 5, 6, 7, 8, 9], [0, 5, 6, 1, 1, 1], [0, 5, 6, 7, 1, 1]])
    attention = (input_ids != 1).long()
    target = torch.randn(3, 128)
    results = {}

    for name in ("cpu", device):
        head = SAEPooling(16, 128, k=4, special_token_ids=[0], trainable=True, chunk_size=5)
        head.load_state_dict(reference.state_dict())
        head.to(name)
        # A fresh leaf on each device: on the CPU, ``to`` would hand back ``states`` itself.
        inputs = states.clone().to(name).requires_grad_(True)
        features = {
            "token_embeddings": inputs,
            "input_ids": input_ids.to(name),
            "attention_mask": attention.to(name),
            "prompt_length": 1,
        }
        pooled = head(features)["sentence_embedding"]
        (pooled * target.to(name)).sum().backward()
        results[name] = (pooled.detach().cpu(), grad_of(inputs).cpu(), grad_of(head.encoder_weight).cpu())

    assert results[device][0].shape == (3, 128)
    for fast, exact in zip(results[device], results["cpu"], strict=True):
        assert torch.allclose(fast, exact, atol=1e-4)
