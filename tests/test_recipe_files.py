"""The recipes run and carry the settings of their sources; queries can have their own encoder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import ModuleType

import apis
import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, save_topk_sae

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import RECIPE_DIR, arguments

from muscari.training.caps import cap_label  # noqa: E402

RECIPES = sorted(RECIPE_DIR.glob("*.args"))


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.stem)
def test_every_recipe_runs_on_the_test_model(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path, recipe: Path
) -> None:
    """A recipe is a file of options with its sources; it must parse and train end to end."""
    if "--lora-rank" in recipe.read_text(encoding="utf-8"):
        pytest.importorskip("peft", reason="the recipe trains low-rank adapters (the llm extra)")
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    scored = [{**row, "score.pos": 4.0, "score.neg": [1.0 - index for index in range(len(row["neg"]))]} for row in rows]
    train = tmp_path / "scored.jsonl"
    train.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in scored) + "\n", encoding="utf-8")
    torch.manual_seed(42)
    sae_dir = save_topk_sae(
        tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32, "normalize_inputs": True}
    )
    small = (
        *("--sae", str(sae_dir), "--data-files", str(train)),
        *("--positive-score-column", "score.pos", "--negative-score-column", "score.neg"),
        *("--max-steps", "3", "--batch-size", "4", "--gradient-accumulation", "1", "--negatives", "2"),
        *("--max-seq-length", "32", "--no-bf16"),
    )
    written = example.build_parser().parse_args([f"@{recipe}", "--out-dir", "x", "--data-files", "x"])

    result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", f"@{recipe}", *small))

    assert written.head in ("sae", "vocab", "mlm") and written.max_steps > 3
    assert result["head"] == written.head and len(result["train_log"]) > 0
    assert 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


def test_the_recipes_carry_the_settings_of_their_sources(example: ModuleType) -> None:
    by_name = {
        path.stem: example.build_parser().parse_args([f"@{path}", "--out-dir", "x", "--data-files", "x"])
        for path in RECIPES
    }
    slideon, sae_splade = by_name["slideon"], by_name["sae-splade"]

    assert (slideon.loss_scale, slideon.sae_k, slideon.sae_saturation) == (50.0, 32, "none")
    assert (slideon.load_balance_weight, slideon.distill_weight, slideon.contrastive_weight) == (0.01, 1.0, 1.0)
    assert [cap_label(cap) for cap in slideon.train_caps][:2] == ["32/512", "32/1024"]
    assert slideon.batch_size * slideon.gradient_accumulation == 128 and slideon.bf16
    assert (sae_splade.contrastive_weight, sae_splade.distill_weight, sae_splade.margin_mse_weight) == (0.0, 1.0, 0.05)
    assert example.regularizer_weights(sae_splade) == (0.06, 0.04) and sae_splade.sae_k == 8
    yast, rescaled, shizuku = by_name["japanese-splade-yast"], by_name["rescaled-splade"], by_name["shizuku-vocab"]
    assert (yast.soft_label_weight, yast.contrastive_weight, yast.distill_weight) == (1.0, 0.0, 0.0)
    assert (yast.query_regularizer, yast.document_regularizer, yast.noise_tokens) == ("l1", "l1", "penalty")
    assert (rescaled.head, rescaled.head_divisor) == ("mlm", 8.0) and example.regularizer_weights(rescaled) == (
        5e-2,
        3e-3,
    )
    assert (shizuku.noise_tokens, shizuku.mini_batch_size, shizuku.shift) == ("mask", 32, "0")
    v1, v2 = by_name["sparseup-v1"], by_name["sparseup-v2"]
    assert (v1.shift, v1.fan_out, v1.fold_vocabulary, v1.train_caps) == ("auto", 12, True, None)
    assert v2.train_cap_weights == [0.05, 0.08, 0.1, 0.8] and len(v2.train_caps) == 4


@pytest.mark.parametrize("head", ["vocab", "sae"])
def test_queries_can_have_a_smaller_encoder_of_their_own(
    example: ModuleType, tiny_model_dir: Path, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path, head: str
) -> None:
    """``--query-model`` trains and saves a routed model whose query side is the second encoder."""
    from tiny import build_tiny_encoder

    from muscari.heads import head_of, is_asymmetric, route_modules

    small = build_tiny_encoder(tmp_path / "small", with_head=head == "vocab", hidden_size=16, seed=7)
    extra = ["--query-model", str(small), "--max-steps", "4"]
    if head == "sae":
        sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
        extra += ["--sae", str(sae_dir)]
    large = tiny_mlm_dir if head == "vocab" else tiny_model_dir

    result = example.run(arguments(example, head, large, data, tmp_path / "out", *extra))
    saved = apis.retrieval_evaluation().load_model(
        apis.retrieval_evaluation()
        .build_parser()
        .parse_args(["--model", str(tmp_path / "out" / "model"), "--out", "x"])
    )

    assert result["query_model"] == small.name and is_asymmetric(saved)  # no directory layout
    assert route_modules(saved, "query")[0].auto_model.config.hidden_size == 16
    assert route_modules(saved, "document")[0].auto_model.config.hidden_size == HIDDEN_SIZE
    assert math.isfinite(result["train_log"][-1]["loss"])
    if head == "sae":
        assert head_of(saved, "query").trainable and not head_of(saved, "document").trainable
