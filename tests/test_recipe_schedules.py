"""The retrieval example's loss scale schedule and training under caps."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest
import torch

if TYPE_CHECKING:
    from transformers import TrainerControl, TrainerState, TrainingArguments

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import _DotLoss, arguments

from muscari.training.losses import (  # noqa: E402
    ContrastiveWithDistillation,
    MatryoshkaCaps,
)
from muscari.training.schedules import LossScaleSchedule  # noqa: E402


def test_the_loss_scale_follows_its_schedule(
    example: ModuleType,
    tiny_mlm_dir: Path,
    data: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Loss:
        scale = 0.2

    with pytest.warns(FutureWarning, match="removed in muscari 2.0"):
        schedule = LossScaleSchedule(Loss, 0.2, 1.0, warmup_ratio=0.5)
    assert schedule.scale_at(0, 100) == pytest.approx(0.2)
    assert schedule.scale_at(25, 100) == pytest.approx(0.2 * 5**0.5)  # halfway on a geometric path
    assert schedule.scale_at(50, 100) == schedule.scale_at(99, 100) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        LossScaleSchedule(Loss, 0.0, 1.0)

    seen: list[float] = []
    original = LossScaleSchedule.on_step_begin

    def record(
        self: LossScaleSchedule,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        original(self, args, state, control, **kwargs)
        seen.append(self.loss.scale)

    monkeypatch.setattr(LossScaleSchedule, "on_step_begin", record)
    extra = ("--loss-scale", "0.25", "--loss-scale-end", "1.0", "--mini-batch-size", "4")
    with pytest.warns(FutureWarning, match="--loss-scale-end"):
        result = example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", *extra))
    assert seen == pytest.approx([0.25, 0.25 * 4 ** (1 / 3), 0.25 * 4 ** (2 / 3)])  # three steps
    assert (result["loss_scale"], result["loss_scale_end"]) == (0.25, 1.0)


def test_matryoshka_caps_add_up_the_loss_under_each_cap() -> None:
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
    assert isinstance(expected, torch.Tensor)
    assert set(loss) == {"base_loss"} and float(loss["base_loss"].detach()) == pytest.approx(float(expected.detach()))

    # Only the level without a cap sends a gradient to a weight outside the largest three of a query.
    capped = MatryoshkaCaps(inner, levels[:2]).compute_loss_from_embeddings([queries, *documents])["base_loss"]
    (gradient,) = torch.autograd.grad(capped, queries)
    kept = keep_largest(queries.detach(), 3) > 0
    assert (gradient[~kept] == 0).all() and (gradient[kept] != 0).any()
    assert MatryoshkaCaps(inner, levels[:2]).cap_weights == [0.5, 0.5]


def test_matryoshka_caps_take_a_grid_and_keep_the_parts_of_the_inner_loss(tiny_mlm_dir: Path) -> None:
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

    assert grid.caps == [(8, 16), (8, 8), (4, 16), (4, 8)] and grid.cap_weights == [0.25] * 4
    assert set(losses) == {"base_loss", "distillation_loss"}
    plain = inner.compute_loss_from_embeddings(embeddings, labels)
    assert {name: float(value) for name, value in uncapped.items()} == pytest.approx(
        {name: float(value) for name, value in plain.items()}
    )
    assert float(losses["base_loss"]) != pytest.approx(float(plain["base_loss"]))
    assert grid.get_config_dict()["caps"] == ["8/16", "8/8", "4/16", "4/8"]
    for levels, weights in (([], None), ([(0, 4)], None), ([(2, 4)], [0.5, 0.5]), ([(2, 4)], [-1.0])):
        with pytest.raises(ValueError):
            MatryoshkaCaps(inner, levels, weights)
    with pytest.raises(ValueError, match="compute_loss_from_embeddings"):
        MatryoshkaCaps(torch.nn.Identity(), [(2, 4)])


def test_training_under_caps_runs_with_gradcache(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    extra = (
        *("--shift", "auto", "--shift-quantile", "0.9", "--fan-out", "4", "--mini-batch-size", "3"),
        *("--train-caps", "2/4", "4/8", "full"),
        *("--train-cap-weights", "0.1", "0.1", "0.8"),
    )
    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))

    assert result["train_caps"] == ["2/4", "4/8", "full"] and result["train_cap_weights"] == [0.1, 0.1, 0.8]
    assert len(result["train_log"]) > 0 and 0 <= result["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1
