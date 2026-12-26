"""The retrieval example with a teacher: labels, and a loss that is the sum of its parts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import ModuleType

import pytest
import torch

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import arguments

from muscari.training.losses import (  # noqa: E402
    ContrastiveWithDistillation,
)


def test_distillation_adds_teacher_labels_and_trains(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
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


def test_the_combined_loss_is_the_sum_of_its_parts(example: ModuleType, tiny_mlm_dir: Path) -> None:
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
        model, scale=0.5, distill_weight=2.0, student_temperature=1.5, teacher_temperature=2.0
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
        model,
        scale=0.5,
        distill_weight=2.0,
        student_temperature=1.5,
        teacher_temperature=2.0,
        squared_temperature_factor=True,
    ).compute_loss_from_embeddings(embeddings, labels)
    assert scaled["distillation_loss"] == pytest.approx(2.0 * float(distillation))
    # By default the model's scores enter the KL with the factor of the contrastive loss.
    assert ContrastiveWithDistillation(model, scale=0.2).student_temperature == pytest.approx(5.0)
    # Without the contrastive part and with MarginMSE: the loss of SPLADE-v3 and SAE-SPLADE.
    from sentence_transformers.sparse_encoder.losses import SparseMarginMSELoss

    teacher_only = ContrastiveWithDistillation(
        model, distill_weight=1.0, contrastive_weight=0.0, margin_mse_weight=0.05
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
        model, distill_weight=0.0, contrastive_weight=0.0, soft_label_weight=2.0
    ).compute_loss_from_embeddings(embeddings, labels)
    scores = torch.stack([(embeddings[0] * column).sum(dim=1) for column in embeddings[1:]], dim=1)
    by_hand = -(torch.sigmoid(labels) * scores.log_softmax(dim=1)).sum(dim=1).mean()
    assert set(soft) == {"soft_label_loss"} and float(soft["soft_label_loss"]) == pytest.approx(2.0 * float(by_hand))
    with pytest.raises(ValueError, match="weights"):
        ContrastiveWithDistillation(model, distill_weight=0.0, contrastive_weight=0.0)
    with pytest.raises(ValueError, match="teacher"):
        combined.compute_loss_from_embeddings(embeddings, None)


def test_setting_the_scale_moves_the_kl_part_with_the_contrastive_part(example: ModuleType, tiny_mlm_dir: Path) -> None:
    """A schedule sets ``scale`` on the loss; the KL must then read the scores with the same factor."""
    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.losses import SparseDistillKLDivLoss
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    from muscari.training.schedules import LossScaleSchedule

    model = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )
    torch.manual_seed(0)
    embeddings = [torch.rand(4, 23) for _ in range(3)]
    labels = torch.tensor([[2.0, -1.0], [0.5, 0.0], [3.0, 1.0], [-1.0, -2.0]])

    def kl_at(temperature: float) -> float:
        plain = SparseDistillKLDivLoss(model, student_temperature=temperature, teacher_temperature=1.0)
        return float(plain.compute_loss_from_embeddings(embeddings, labels)) / temperature**2

    loss = ContrastiveWithDistillation(model, scale=0.1)
    with pytest.warns(FutureWarning, match="deprecated"):
        schedule = LossScaleSchedule(loss, 0.1, 1.0)
    before = loss.compute_loss_from_embeddings(embeddings, labels)
    loss.scale = schedule.scale_at(100, 100)
    after = loss.compute_loss_from_embeddings(embeddings, labels)

    assert (loss.scale, loss.student_temperature) == pytest.approx((1.0, 1.0))
    assert float(before["distillation_loss"]) == pytest.approx(kl_at(10.0))
    assert float(after["distillation_loss"]) == pytest.approx(kl_at(1.0))
    assert float(after["distillation_loss"]) != pytest.approx(float(before["distillation_loss"]))
    assert float(after["base_loss"]) != pytest.approx(float(before["base_loss"]))

    # A student temperature that was given stays where it was put.
    fixed = ContrastiveWithDistillation(model, scale=0.1, student_temperature=2.0)
    fixed.scale = 1.0
    assert fixed.compute_loss_from_embeddings(embeddings, labels)["distillation_loss"] == pytest.approx(kl_at(2.0))


def test_the_recipe_schedules_the_scale_of_the_whole_loss(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    extra: tuple[str, ...] = ("--distill-weight", "1", "--loss-scale", "0.1", "--loss-scale-end", "1.0")
    extra += ("--positive-score-column", "score.pos", "--negative-score-column", "score.neg")
    args = arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", *extra)

    with pytest.warns(FutureWarning, match="--loss-scale-end"):
        _, callbacks = example.build_loss(example.build_model(args), args)
    (schedule,) = [callback for callback in callbacks if hasattr(callback, "scale_at")]

    assert isinstance(schedule.loss, ContrastiveWithDistillation)
    schedule.loss.scale = schedule.scale_at(10, 10)
    assert schedule.loss.student_temperature == pytest.approx(1.0)
