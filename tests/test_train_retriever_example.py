"""The retrieval example must train both heads and agree with the probe before training."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import apis
import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, make_rows, write_jsonl

from muscari import TopKSAE, load_sae, save_topk_sae
from muscari.analysis.probe import probe_reranking

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from muscari.training.caps import cap_label  # noqa: E402
from muscari.training.losses import (  # noqa: E402
    ContrastiveWithDistillation,
    L1Regularizer,
    MatryoshkaCaps,
    TokenPenalty,
)
from muscari.training.schedules import LossScaleSchedule, WeightWarmup  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RECIPE_DIR = EXAMPLES / "train_retriever" / "recipes"


@pytest.fixture(scope="module")
def example():
    """The recipe package ``examples/train_retriever``, imported as ``train_retriever``."""
    sys.path.insert(0, str(EXAMPLES))
    try:
        return importlib.import_module("train_retriever")
    finally:
        sys.path.remove(str(EXAMPLES))


@pytest.fixture
def data(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", make_rows(64))
    candidates = [
        {"q_id": f"q{index}", "query": row["anc"], "text": text, "label": label}
        for index, row in enumerate(make_rows(10, seed=7))
        for text, label in ((row["neg"][0], 0), (row["pos"], 1), (row["neg"][1], 0))
    ]
    return train, write_jsonl(tmp_path / "rerank.jsonl", candidates)


def arguments(example, head: str, model: Path, data, out: Path, *extra: str):
    train, rerank = data
    return example.build_parser().parse_args(
        [
            *("--head", head),
            *("--model", str(model)),
            *("--out", str(out)),
            *("--query-prompt", QUERY_PROMPT),
            *("--document-prompt", DOCUMENT_PROMPT),
            *("--max-seq-length", "32"),
            *("--data-files", str(train)),
            *("--query-column", "anc"),
            *("--positive-column", "pos"),
            *("--negative-column", "neg"),
            *("--max-steps", "3"),
            *("--batch-size", "8"),
            *("--learning-rate", "1e-3"),
            *("--eval-files", str(rerank)),
            *("--eval-group-column", "q_id"),
            *("--eval-queries", "0"),
            *("--device", "cpu"),
            *extra,
        ]
    )


def test_sae_head_starts_at_the_probe_result_and_trains(example, tiny_model_dir, source, data, tmp_path):
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    args = arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", "--sae", str(sae_dir))

    result = example.run(args)

    examples = apis.retrieval_evaluation().reranking_examples(data_files=[str(data[1])], group_column="q_id")
    probe = probe_reranking(source, load_sae(sae_dir), examples, query_kind=QUERY_PROMPT, document_kind=DOCUMENT_PROMPT)
    before, after = result["before"]["reranking"], result["after"]["reranking"]
    assert before["caps"]["full"]["ndcg@10"] == pytest.approx(probe["sparse"]["plain"]["ndcg@10"])
    assert before["caps"]["full"]["l0_query"] == pytest.approx(probe["sparse"]["l0"]["query"])
    assert before["caps"]["full"]["l0_document"] == pytest.approx(probe["sparse"]["l0"]["document"])
    assert (before["dimensions"], before["queries"], result["train_rows"]) == (96, 10, 24)
    assert after["per_query"] != before["per_query"] and after["caps"]["full"]["flops"] > 0
    assert json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))["head"] == "sae"
    assert (tmp_path / "out" / "model" / "modules.json").exists()


def test_a_stopped_run_continues_from_its_checkpoint(example, tiny_model_dir, data, tmp_path, monkeypatch):
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    out = tmp_path / "out"
    args = arguments(example, "sae", tiny_model_dir, data, out, "--sae", str(sae_dir), "--max-steps", "10")
    first = example.run(args)
    assert not first["resumed"] and sorted(path.name for path in (out / "checkpoints").iterdir()) == ["checkpoint-10"]

    calls = []
    run_module = importlib.import_module("train_retriever.run")
    original = run_module.evaluate
    monkeypatch.setattr(run_module, "evaluate", lambda *a, **k: calls.append(1) or original(*a, **k))
    (out / "results.json").unlink()
    again = example.run(args)

    assert again["resumed"] and again["before"] == first["before"]
    assert len(calls) == 1  # only the evaluation after training ran again


def test_mlm_head_trains_with_the_same_recipe(example, tiny_mlm_dir, data, tmp_path):
    result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", "--negatives", "2"))

    assert result["before"]["reranking"]["dimensions"] == 23  # the tiny vocabulary
    assert set(result["before"]["reranking"]["caps"]["full"]) == {
        "ndcg@10",
        "mrr@10",
        "l0_query",
        "l0_document",
        "flops",
    }
    assert 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1 and result["train_seconds"] > 0


def test_each_head_needs_its_own_argument(example, tiny_model_dir, data, tmp_path):
    with pytest.raises(SystemExit, match="--sae"):
        example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "out"))


def test_vocabulary_head_estimates_its_shift_and_trains_with_gradcache(example, tiny_mlm_dir, data, tmp_path):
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
    assert before["l0_query"] > 0 and 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


def test_the_capped_probability_head_trains_without_a_regulariser(example, tiny_mlm_dir, data, tmp_path):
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


def test_a_trainable_sae_head_changes_its_encoder(example, tiny_model_dir, data, tmp_path):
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
    assert not torch.equal(trained[1].encoder_weight.detach(), load_sae(sae_dir).encoder_weight)


def test_listed_queries_are_kept_out_of_the_training_rows(example, tiny_mlm_dir, data, tmp_path):
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    listed = tmp_path / "evaluation-queries.txt"
    listed.write_text(f"  {rows[0]['anc']}\n\n{rows[3]['anc']}\nnot a training query\n", encoding="utf-8")
    args = arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", "--exclude-queries", str(listed))

    kept = example.training_rows(rows, args)
    everything = example.training_rows(rows, arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out"))

    dropped = {rows[0]["anc"], rows[3]["anc"]}
    assert not dropped & set(kept["anchor"]) and dropped <= set(everything["anchor"])
    assert kept["anchor"] == [row["anc"] for row in rows if row["anc"] not in dropped][: len(kept)]
    assert len(kept) == len(everything)  # later rows fill the places of the dropped ones
    assert example.normalise_query(" ＡＢＣ　") == "ABC"


def test_distillation_adds_teacher_labels_and_trains(example, tiny_mlm_dir, data, tmp_path):
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    scored = [
        {**row, "score.pos": 0.9, "score.neg": [0.2 + 0.01 * index for index in range(len(row["neg"]))]} for row in rows
    ]
    scored[1]["score.neg"] = scored[1]["score.neg"][:-1]  # scores that do not match the negatives: skipped
    train = tmp_path / "scored.jsonl"
    train.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in scored) + "\n", encoding="utf-8")
    extra = (
        *("--data-files", str(train)),
        *("--positive-score-column", "score.pos"),
        *("--negative-score-column", "score.neg"),
        *("--distill-weight", "1.0"),
        *("--teacher-temperature", "0.5"),
        "--teacher-probabilities",
        *("--mini-batch-size", "4"),
    )
    args = arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", *extra)

    dataset = example.training_rows(scored, args)
    result = example.run(args)

    logit = lambda p: math.log(p / (1 - p))  # noqa: E731
    assert dataset.column_names == ["anchor", "positive", "negative_1", "label"]
    assert dataset["label"][0] == pytest.approx([logit(0.9), logit(0.2)])
    assert dataset["anchor"] == [row["anc"] for index, row in enumerate(rows) if index != 1][: len(dataset)]
    assert result["distill_weight"] == 1.0 and result["train_rows"] == len(dataset)
    assert any("distillation_loss" in key for entry in result["train_log"] for key in entry)
    with pytest.raises(SystemExit, match="score columns"):
        example.training_rows(
            rows, arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "x", "--distill-weight", "1")
        )


def test_the_combined_loss_is_the_sum_of_its_parts(example, tiny_mlm_dir):
    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.losses import SparseDistillKLDivLoss, SparseMultipleNegativesRankingLoss
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    model = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )
    torch.manual_seed(0)
    embeddings = [torch.rand(4, 23) for _ in range(3)]
    labels = torch.tensor([[2.0, -1.0], [0.5, 0.0], [3.0, 1.0], [-1.0, -2.0]])
    combined = ContrastiveWithDistillation(
        model, scale=0.5, weight=2.0, student_temperature=1.5, teacher_temperature=2.0
    )

    losses = combined.compute_loss_from_embeddings(embeddings, labels)

    contrastive = SparseMultipleNegativesRankingLoss(model, scale=0.5).compute_loss_from_embeddings(embeddings, labels)
    distillation = SparseDistillKLDivLoss(
        model, student_temperature=1.5, teacher_temperature=2.0
    ).compute_loss_from_embeddings(embeddings, labels)
    assert losses["base_loss"] == pytest.approx(float(contrastive))
    # The weight multiplies the plain KL divergence: the library's squared-temperature factor is divided out.
    assert losses["distillation_loss"] == pytest.approx(2.0 * float(distillation) / 1.5**2)
    scaled = ContrastiveWithDistillation(
        model, scale=0.5, weight=2.0, student_temperature=1.5, teacher_temperature=2.0, squared_temperature_factor=True
    ).compute_loss_from_embeddings(embeddings, labels)
    assert scaled["distillation_loss"] == pytest.approx(2.0 * float(distillation))
    # By default the model's scores enter the KL with the factor of the contrastive loss.
    assert ContrastiveWithDistillation(model, scale=0.2).student_temperature == pytest.approx(5.0)
    # Without the contrastive part and with MarginMSE: the loss of SPLADE-v3 and SAE-SPLADE.
    from sentence_transformers.sparse_encoder.losses import SparseMarginMSELoss

    teacher_only = ContrastiveWithDistillation(
        model, weight=1.0, contrastive_weight=0.0, margin_mse_weight=0.05
    ).compute_loss_from_embeddings(embeddings, labels)
    margin_mse = SparseMarginMSELoss(model).compute_loss_from_embeddings(embeddings, labels)
    plain_kl = SparseDistillKLDivLoss(
        model, student_temperature=1.0, teacher_temperature=1.0
    ).compute_loss_from_embeddings(embeddings, labels)
    assert set(teacher_only) == {"distillation_loss", "margin_mse_loss"}
    assert teacher_only["margin_mse_loss"] == pytest.approx(0.05 * float(margin_mse))
    assert teacher_only["distillation_loss"] == pytest.approx(float(plain_kl))
    # The teacher's probabilities as soft labels, not normalised: the loss of the YAST models.
    soft = ContrastiveWithDistillation(
        model, weight=0.0, contrastive_weight=0.0, soft_label_weight=2.0
    ).compute_loss_from_embeddings(embeddings, labels)
    scores = torch.stack([(embeddings[0] * column).sum(dim=1) for column in embeddings[1:]], dim=1)
    by_hand = -(torch.sigmoid(labels) * scores.log_softmax(dim=1)).sum(dim=1).mean()
    assert set(soft) == {"soft_label_loss"} and float(soft["soft_label_loss"]) == pytest.approx(2.0 * float(by_hand))
    with pytest.raises(ValueError, match="weights"):
        ContrastiveWithDistillation(model, weight=0.0, contrastive_weight=0.0)
    with pytest.raises(ValueError, match="teacher"):
        combined.compute_loss_from_embeddings(embeddings, None)


def test_the_loss_scale_follows_its_schedule(example, tiny_mlm_dir, data, tmp_path):
    class Loss:
        scale = 0.2

    schedule = LossScaleSchedule(Loss, 0.2, 1.0, share=0.5)
    assert schedule.scale_at(0, 100) == pytest.approx(0.2)
    assert schedule.scale_at(25, 100) == pytest.approx(0.2 * 5**0.5)  # halfway on a geometric path
    assert schedule.scale_at(50, 100) == schedule.scale_at(99, 100) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        LossScaleSchedule(Loss, 0.0, 1.0)

    seen = []
    original = LossScaleSchedule.on_step_begin

    def record(self, args, state, control, **kwargs):
        original(self, args, state, control, **kwargs)
        seen.append(self.loss.scale)

    LossScaleSchedule.on_step_begin = record
    try:
        extra = ("--loss-scale", "0.25", "--loss-scale-end", "1.0", "--mini-batch-size", "4")
        result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", *extra))
    finally:
        LossScaleSchedule.on_step_begin = original
    assert seen == pytest.approx([0.25, 0.25 * 4 ** (1 / 3), 0.25 * 4 ** (2 / 3)])  # three steps
    assert (result["loss_scale"], result["loss_scale_end"]) == (0.25, 1.0)


def test_diagnose_reports_before_training_and_can_stop_there(example, tiny_mlm_dir, data, tmp_path):
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    scored = [{**row, "score.pos": 3.0, "score.neg": [0.5 - index for index in range(len(row["neg"]))]} for row in rows]
    train = tmp_path / "scored.jsonl"
    train.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in scored) + "\n", encoding="utf-8")
    extra = (
        *("--data-files", str(train)),
        *("--shift", "auto", "--fan-out", "4", "--loss-scale", "0.3"),
        *("--positive-score-column", "score.pos", "--negative-score-column", "score.neg", "--distill-weight", "1"),
        *("--diagnose", "8", "--diagnose-only"),
    )

    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))

    report = result["diagnostics"]
    assert set(report) == {"rows", "head", "projection", "logits", "contrastive", "teacher"} and report["rows"] == 8
    assert report["projection"]["tied"] is True and report["projection"]["mean_row_norm"] > 0
    assert "0.3" in report["contrastive"]["scales"] and report["contrastive"]["batch_size"] == 8
    assert report["logits"]["shift"] == pytest.approx(
        json.loads((tmp_path / "out" / "diagnostics.json").read_text())["logits"]["shift"]
    )
    assert report["teacher"]["margin_quantiles"]["0.5"] == pytest.approx(2.5)  # 3.0 against the best negative, 0.5
    assert not (tmp_path / "out" / "results.json").exists() and not (tmp_path / "out" / "model").exists()
    with pytest.raises(SystemExit, match="--diagnose ROWS"):
        example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "x", "--diagnose-only"))


class _DotLoss(torch.nn.Module):
    """Minus the mean score of each query with its own documents: a loss whose gradient is easy to read."""

    def compute_loss_from_embeddings(self, embeddings, labels=None):
        return -sum((embeddings[0] * column).sum(dim=1).mean() for column in embeddings[1:])


def test_matryoshka_caps_add_up_the_loss_under_each_cap():
    from muscari.training.caps import keep_largest

    torch.manual_seed(0)
    queries = torch.rand(3, 12, requires_grad=True)
    documents = [torch.rand(3, 12, requires_grad=True) for _ in range(2)]
    inner = _DotLoss()
    levels = [(2, 4), (3, 6), (None, None)]
    weights = [0.1, 0.2, 0.7]

    loss = MatryoshkaCaps(inner, levels, weights).compute_loss_from_embeddings([queries, *documents])

    expected = sum(
        weight
        * inner.compute_loss_from_embeddings([keep_largest(queries, q), *(keep_largest(d, c) for d in documents)])
        for (q, c), weight in zip(levels, weights, strict=True)
    )
    assert set(loss) == {"base_loss"} and float(loss["base_loss"].detach()) == pytest.approx(float(expected.detach()))

    # Only the level without a cap sends a gradient to a weight outside the largest three of a query.
    capped = MatryoshkaCaps(inner, levels[:2]).compute_loss_from_embeddings([queries, *documents])["base_loss"]
    (gradient,) = torch.autograd.grad(capped, queries)
    kept = keep_largest(queries.detach(), 3) > 0
    assert (gradient[~kept] == 0).all() and (gradient[kept] != 0).any()
    assert MatryoshkaCaps(inner, levels[:2]).weights == [0.5, 0.5]


def test_matryoshka_caps_take_a_grid_and_keep_the_parts_of_the_inner_loss(tiny_mlm_dir):
    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    model = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )
    torch.manual_seed(0)
    embeddings = [torch.rand(4, 23) for _ in range(3)]
    labels = torch.tensor([[2.0, -1.0], [0.5, 0.0], [3.0, 1.0], [-1.0, -2.0]])
    inner = ContrastiveWithDistillation(model, scale=0.5)

    grid = MatryoshkaCaps.grid(inner, (8, 4), (16, 8))
    losses = grid.compute_loss_from_embeddings(embeddings, labels)
    uncapped = MatryoshkaCaps(inner, [(None, None)]).compute_loss_from_embeddings(embeddings, labels)

    assert grid.levels == [(8, 16), (8, 8), (4, 16), (4, 8)] and grid.weights == [0.25] * 4
    assert set(losses) == {"base_loss", "distillation_loss"}
    plain = inner.compute_loss_from_embeddings(embeddings, labels)
    assert {name: float(value) for name, value in uncapped.items()} == pytest.approx(
        {name: float(value) for name, value in plain.items()}
    )
    assert float(losses["base_loss"]) != pytest.approx(float(plain["base_loss"]))
    assert grid.get_config_dict()["levels"] == ["8/16", "8/8", "4/16", "4/8"]
    for levels, weights in (([], None), ([(0, 4)], None), ([(2, 4)], [0.5, 0.5]), ([(2, 4)], [-1.0])):
        with pytest.raises(ValueError):
            MatryoshkaCaps(inner, levels, weights)
    with pytest.raises(ValueError, match="compute_loss_from_embeddings"):
        MatryoshkaCaps(torch.nn.Identity(), [(2, 4)])


def test_training_under_caps_runs_with_gradcache(example, tiny_mlm_dir, data, tmp_path):
    extra = (
        *("--shift", "auto", "--shift-quantile", "0.9", "--fan-out", "4", "--mini-batch-size", "3"),
        *("--train-caps", "2/4", "4/8", "full"),
        *("--train-cap-weights", "0.1", "0.1", "0.8"),
    )
    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))

    assert result["train_caps"] == ["2/4", "4/8", "full"] and result["train_cap_weights"] == [0.1, 0.1, 0.8]
    assert len(result["train_log"]) > 0 and 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


def test_the_load_balance_term_trains_an_sae_head_and_its_gate(example, tiny_model_dir, data, tmp_path):
    from sentence_transformers.sparse_encoder import SparseEncoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    extra = ("--sae", str(sae_dir), "--trainable-sae", "--sae-latent-gate", "--sae-saturation", "none")
    balanced = (*extra, "--load-balance-weight", "0.01", "--train-caps", "2/4", "4/8")

    result = example.run(arguments(example, "sae", tiny_model_dir, data, tmp_path / "out", *balanced))

    trained = SparseEncoder(str(tmp_path / "out" / "model"), device="cpu", trust_remote_code=True)
    assert result["load_balance_weight"] == 0.01 and result["head_config"]["latent_gate"] is True
    assert any("load_balance_loss" in key for entry in result["train_log"] for key in entry)
    assert not torch.equal(trained[1].gate.detach(), torch.ones(96))
    assert trained[1].balance_terms is None
    with pytest.raises(SystemExit, match="--load-balance-weight"):
        example.run(
            arguments(example, "sae", tiny_model_dir, data, tmp_path / "x", *balanced, "--mini-batch-size", "3")
        )


RECIPES = sorted(RECIPE_DIR.glob("*.args"))


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.stem)
def test_every_recipe_runs_on_the_test_model(example, tiny_mlm_dir, data, tmp_path, recipe):
    """A recipe is a file of options with its sources; it must parse and train end to end."""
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
    written = example.build_parser().parse_args([f"@{recipe}", "--out", "x", "--data-files", "x"])

    result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", f"@{recipe}", *small))

    assert written.head in ("sae", "vocab", "mlm") and written.max_steps > 3
    assert result["head"] == written.head and len(result["train_log"]) > 0
    assert 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


def test_the_recipes_carry_the_settings_of_their_sources(example):
    by_name = {
        path.stem: example.build_parser().parse_args([f"@{path}", "--out", "x", "--data-files", "x"])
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


def test_the_token_penalty_and_the_l1_regulariser_are_plain_sums():
    torch.manual_seed(0)
    embeddings = [torch.rand(3, 10) for _ in range(3)]
    penalty = TokenPenalty(_DotLoss(), [7, 2, 2], weight=0.5)

    losses = penalty.compute_loss_from_embeddings(embeddings)

    expected = 0.5 * sum(float(column[:, [2, 7]].sum()) for column in embeddings)
    assert float(losses["token_penalty_loss"]) == pytest.approx(expected)
    assert float(losses["base_loss"]) == pytest.approx(float(_DotLoss().compute_loss_from_embeddings(embeddings)))
    assert float(L1Regularizer().compute_loss_from_embeddings(embeddings[0])) == pytest.approx(
        float(embeddings[0].sum(dim=1).mean())
    )

    warmup = WeightWarmup(penalty, "factor", share=0.5)
    assert [warmup.value_at(step, 100) for step in (0, 25, 50, 100)] == pytest.approx([0.0, 0.25, 1.0, 1.0])
    penalty.factor = warmup.value_at(25, 100)
    assert float(penalty.compute_loss_from_embeddings(embeddings)["token_penalty_loss"]) == pytest.approx(expected / 4)
    with pytest.raises(ValueError):
        TokenPenalty(_DotLoss(), [])
    with pytest.raises(ValueError, match="share"):
        WeightWarmup(penalty, "factor", share=0.0)


def test_noise_tokens_can_be_penalised_or_masked_and_the_vocabulary_folded(example, tiny_mlm_dir, data, tmp_path):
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


def test_pre_training_on_pairs_gives_a_model_that_fine_tuning_starts_from(example, tiny_mlm_dir, data, tmp_path):
    recipes = RECIPE_DIR
    small = ("--max-steps", "3", "--batch-size", "8", "--mini-batch-size", "4", "--max-seq-length", "32")
    pairs = arguments(
        example, "vocab", tiny_mlm_dir, data, tmp_path / "cpt", f"@{recipes / 'sparseup-cpt.args'}", *small
    )

    pretrained = example.run(pairs)
    dataset = example.training_rows([json.loads(line) for line in data[0].read_text().splitlines()], pairs)
    tuned = example.run(
        arguments(
            example,
            "vocab",
            tmp_path / "cpt" / "model",
            data,
            tmp_path / "tuned",
            f"@{recipes / 'sparseup-v1.args'}",
            *("--negatives", "2", *small),
        )
    )

    assert pairs.negatives == 0 and dataset.column_names == ["anchor", "positive"]
    assert pretrained["head_config"]["fan_out"] == 12 and len(pretrained["train_log"]) > 0
    assert tuned["head_config"]["fold"] is True and 0 <= tuned["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1


@pytest.mark.parametrize("head", ["vocab", "sae"])
def test_queries_can_have_a_smaller_encoder_of_their_own(example, tiny_model_dir, tiny_mlm_dir, data, tmp_path, head):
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


def test_masked_latents_stay_out_of_the_trained_head(example, tiny_model_dir, data, tmp_path):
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
