"""The retrieval example trains every head and agrees with the probe before training."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import apis
import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, module_at

from muscari import TopKSAE, load_sae, save_topk_sae
from muscari.analysis.probe import probe_reranking

if TYPE_CHECKING:
    from muscari import EncoderActivationSource

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import arguments

from muscari.heads import SAEPooling  # noqa: E402


def test_sae_head_starts_at_the_probe_result_and_trains(
    example: ModuleType, tiny_model_dir: Path, source: EncoderActivationSource, data: tuple[Path, Path], tmp_path: Path
) -> None:
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    args = arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", "--sae", str(sae_dir))

    result = example.run(args)

    examples = apis.retrieval_evaluation().reranking_examples(data_files=[str(data[1])], group_column="q_id")
    probe = probe_reranking(source, load_sae(sae_dir), examples, query_kind=QUERY_PROMPT, document_kind=DOCUMENT_PROMPT)
    before, after = result["before"]["reranking"], result["after"]["reranking"]
    assert before["caps"]["full"]["ndcg@10"] == pytest.approx(probe["sparse"]["plain"]["ndcg@10"])
    assert before["caps"]["full"]["query_active_dims"] == pytest.approx(probe["sparse"]["query_active_dims"])
    assert before["caps"]["full"]["document_active_dims"] == pytest.approx(probe["sparse"]["document_active_dims"])
    assert (before["dimensions"], before["queries"], result["train_rows"]) == (96, 10, 24)
    assert after["per_query"] != before["per_query"] and after["caps"]["full"]["avg_flops"] > 0
    assert json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))["head"] == "sae"
    assert (tmp_path / "out" / "model" / "modules.json").exists()


def test_mlm_head_trains_with_the_same_recipe(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", "--negatives", "2"))

    assert result["before"]["reranking"]["dimensions"] == 23  # the tiny vocabulary
    assert set(result["before"]["reranking"]["caps"]["full"]) == {
        "ndcg@10",
        "mrr@10",
        "query_active_dims",
        "document_active_dims",
        "avg_flops",
    }
    assert 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1 and result["train_seconds"] > 0


def test_each_head_needs_its_own_argument(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="--sae"):
        example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "out"))


def test_vocabulary_head_estimates_its_shift_and_trains_with_gradcache(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    extra = ("--shift", "auto", "--shift-quantile", "0.9", "--fan-out", "4", "--mini-batch-size", "3")
    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))
    pooled = example.build_model(
        arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "specials", "--pool-special-tokens")
    )
    assert pooled[-1].special_token_ids == []  # nothing is left out but the prompt

    config = result["head_config"]
    assert config["fan_out"] == 4 and config["shift"] != 0 and config["special_token_ids"]
    assert result["mini_batch_size"] == 3 and len(result["train_log"]) > 0
    before = result["before"]["reranking"]["caps"]["full"]
    assert before["query_active_dims"] > 0 and 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


def test_the_capped_probability_head_trains_without_a_regulariser(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    evaluation = apis.retrieval_evaluation()

    extra = (
        *("--probability-threshold", "0.02", "--energy", "0.25", "--no-saturate", "--fan-out", "4"),
        *("--capacity", "0.1", "--capacity-window", "40", "--regularizer-weight", "0", "--mini-batch-size", "4"),
    )
    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))

    config = result["head_config"]
    assert config["capacity"] == 0.1 and config["capacity_window"] == 40
    loading = ["--model", str(tmp_path / "out" / "model"), "--device", "cpu", "--out", str(tmp_path / "eval.json")]
    saved = evaluation.load_model(evaluation.build_parser().parse_args(loading))[-1].term_capacity
    assert saved.share.sum() > 0 and saved.bias.max() > 0


def test_a_trainable_sae_head_changes_its_encoder(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    from sentence_transformers.sparse_encoder import SparseEncoder

    torch.manual_seed(42)
    sae = TopKSAE(HIDDEN_SIZE, 96, 4)
    sae_dir = save_topk_sae(tmp_path / "sae", sae, {"max_seq_length": 32})
    extra = ("--sae", str(sae_dir), "--trainable-sae", "--sae-k", "3", "--sae-saturation", "none")
    args = arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *extra)

    result = example.run(args)

    trained = SparseEncoder(str(tmp_path / "out" / "model"), device="cpu", trust_remote_code=True)
    assert result["head_config"]["trainable"] is True
    assert (result["head_config"]["k"], result["head_config"]["saturation"]) == (3, "none")
    assert not torch.equal(module_at(trained, 1, SAEPooling).encoder_weight.detach(), load_sae(sae_dir).encoder_weight)


def test_masked_latents_stay_out_of_the_trained_head(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    """``--sae-masked-latents`` gives a head whose vectors never hold those latents, also after saving."""
    from muscari.heads import head_of

    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    extra = ["--sae", str(sae_dir), "--sae-masked-latents", "3", "5", "--max-steps", "2"]

    example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *extra))
    saved = apis.retrieval_evaluation().load_model(
        apis.retrieval_evaluation()
        .build_parser()
        .parse_args(["--model", str(tmp_path / "out" / "model"), "--out", "x"])
    )
    vectors = saved.encode_document(["東京 求人 検索", "名古屋 営業"], convert_to_tensor=True).to_dense()

    assert head_of(saved).masked_latents == [3, 5]
    assert float(vectors[:, [3, 5]].abs().sum()) == 0 and float(vectors.sum()) > 0
