"""The retrieval example's regularisers: load balance, token penalty, L1 and noise tokens."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest
import torch
from tiny import HIDDEN_SIZE, module_at

from muscari import TopKSAE, save_topk_sae

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import _DotLoss, arguments

from muscari.heads import SAEPooling  # noqa: E402
from muscari.training.losses import (  # noqa: E402
    L1Regularizer,
    TokenPenalty,
)
from muscari.training.schedules import WeightWarmup  # noqa: E402


def test_the_load_balance_term_trains_an_sae_head_and_its_gate(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    from sentence_transformers.sparse_encoder import SparseEncoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    extra = ("--sae", str(sae_dir), "--trainable-sae", "--sae-latent-gate", "--sae-saturation", "none")
    balanced = (*extra, "--load-balance-weight", "0.01", "--train-caps", "2/4", "4/8")

    result = example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *balanced))

    trained = SparseEncoder(str(tmp_path / "out" / "model"), device="cpu", trust_remote_code=True)
    assert result["load_balance_weight"] == 0.01 and result["head_config"]["latent_gate"] is True
    assert any("load_balance_loss" in key for entry in result["train_log"] for key in entry)
    head = module_at(trained, 1, SAEPooling)
    assert head.gate is not None and not torch.equal(head.gate.detach(), torch.ones(96))
    assert head.balance_terms is None
    with pytest.raises(SystemExit, match="--load-balance-weight"):
        example.run(
            arguments(example, "sae", tiny_model_dir, data, tmp_path / "x", *balanced, "--mini-batch-size", "3")
        )


def test_the_token_penalty_and_the_l1_regulariser_are_plain_sums() -> None:
    torch.manual_seed(0)
    embeddings = [torch.rand(3, 10) for _ in range(3)]
    penalty = TokenPenalty(_DotLoss(), [7, 2, 2], weight=0.5)

    losses = penalty.compute_loss_from_embeddings(embeddings)

    expected = 0.5 * sum(float(column[:, [2, 7]].sum()) for column in embeddings)
    assert float(losses["token_penalty_loss"]) == pytest.approx(expected)
    assert float(losses["base_loss"]) == pytest.approx(float(_DotLoss().compute_loss_from_embeddings(embeddings)))
    # The regulariser does not read its model, so the tests give it none.
    assert float(L1Regularizer(None).compute_loss_from_embeddings(embeddings[0])) == pytest.approx(  # type: ignore[arg-type]
        float(embeddings[0].sum(dim=1).mean())
    )

    warmup = WeightWarmup(penalty, "factor", warmup_ratio=0.5)
    assert [warmup.value_at(step, 100) for step in (0, 25, 50, 100)] == pytest.approx([0.0, 0.25, 1.0, 1.0])
    penalty.factor = warmup.value_at(25, 100)
    assert float(penalty.compute_loss_from_embeddings(embeddings)["token_penalty_loss"]) == pytest.approx(expected / 4)
    with pytest.raises(ValueError):
        TokenPenalty(_DotLoss(), [])
    with pytest.raises(ValueError, match="warmup_ratio"):
        WeightWarmup(penalty, "factor", warmup_ratio=0.0)

    penalty.factor = warmup.value
    linear = WeightWarmup(penalty, "factor", warmup_ratio=0.5, scheduler_type="linear")
    assert [linear.value_at(step, 100) for step in (0, 25, 50)] == pytest.approx([0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="scheduler_type"):
        WeightWarmup(penalty, "factor", warmup_ratio=0.5, scheduler_type="cosine")


def test_the_l1_regulariser_leaves_out_short_vectors_as_flops_does() -> None:
    """With a threshold, a vector with that many non-zero weights or fewer adds nothing; the mean keeps its row."""
    embeddings = torch.tensor([[1.0, 2.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])

    # As above: the regulariser does not read its model.
    with_threshold = L1Regularizer(None, threshold=2)  # type: ignore[arg-type]
    plain = L1Regularizer(None)  # type: ignore[arg-type]
    assert float(with_threshold.compute_loss_from_embeddings(embeddings)) == pytest.approx(4.0 / 2)
    assert float(plain.compute_loss_from_embeddings(embeddings)) == pytest.approx(7.0 / 2)
    assert with_threshold.get_config_dict() == {"threshold": 2}


def test_noise_tokens_can_be_penalised_or_masked_and_the_vocabulary_folded(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    penalised = example.run(
        arguments(
            example,
            "mlm",
            tiny_mlm_dir,
            data,
            tmp_path / "penalty",
            "--noise-tokens",
            "penalty",
            "--query-regularizer",
            "l1",
        )
    )
    masked = example.run(
        arguments(
            example,
            "vocab",
            tiny_mlm_dir,
            data,
            tmp_path / "mask",
            *("--shift", "auto", "--shift-quantile", "0.9", "--noise-tokens", "mask", "--noise-extra", "東京"),
            *("--fold-vocabulary", "--head-divisor", "2", "--mini-batch-size", "4"),
        )
    )

    assert any("token_penalty_loss" in key for entry in penalised["train_log"] for key in entry)
    assert (penalised["noise_tokens"], penalised["query_regularizer"]) == ("penalty", "l1")
    config = masked["head_config"]
    assert config["fold"] is True and len(config["masked_tokens"]) == 6  # five special tokens and the extra one
    assert masked["head_divisor"] == 2.0 and 0 <= masked["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1
    with pytest.raises(SystemExit, match="--head vocab"):
        example.build_model(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "x", "--fold-vocabulary"))

    # With an encoder of their own for the queries, both heads leave the noise tokens out.
    from muscari.heads import head_of

    options = ("--noise-tokens", "mask", "--noise-extra", "東京", "--query-model", str(tiny_mlm_dir))
    two = example.build_model(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "two", *options))
    assert head_of(two, "query").masked_tokens == head_of(two, "document").masked_tokens == config["masked_tokens"]
