"""Train, evaluate before and after, and save the model and ``results.json``."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.sparse_encoder import (
    SparseEncoder,
    SparseEncoderTrainer,
    SparseEncoderTrainingArguments,
)
from sentence_transformers.sparse_encoder.callbacks import SpladeRegularizerWeightSchedulerCallback

from muscari.data import load_rows
from muscari.evaluation.options import evaluate_from_args as evaluate
from muscari.evaluation.plan import summary

from .diagnose import diagnose
from .guard import build_guard, checkpoints_kept, earlier_alarm, logging_steps, refuse_stopped, watches
from .loss import build_loss
from .model import add_lora, build_model
from .options import build_parser
from .rows import training_rows
from .settings import settings
from .started import check_options, record_options


def _training_dataset(args: argparse.Namespace) -> Dataset:
    names = (
        args.query_column,
        args.positive_column,
        args.negative_column,
        args.positive_score_column,
        args.negative_score_column,
    )
    rows = load_rows(
        dataset=args.dataset,
        subsets=args.subsets,
        data_files=args.data_files,
        split=args.split,
        column_names=[name for name in names if name],
        seed=args.seed,
    )
    return training_rows(rows, args)


def _strict(value: Any) -> Any:
    """``value`` with each number that is not finite (a diverged loss) as None, so that the file is strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_strict(item) for item in value]

    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_strict(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _before(model: SparseEncoder, args: argparse.Namespace, out: Path) -> Any:
    """The evaluation before training, reused from ``before.json`` when the run is started again."""
    path = out / "before.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    result = evaluate(model, args, prefix="eval-", seed=args.seed)
    _write_json(path, result)
    print(json.dumps({"before": summary(result)}, ensure_ascii=False), flush=True)
    return result


def _training_arguments(
    args: argparse.Namespace,
    dataset: Dataset,
    out: Path,
    alarm: dict[str, Any] | None,
) -> SparseEncoderTrainingArguments:
    """The trainer's arguments; an earlier alarm of the guard keeps every checkpoint."""
    prompts = {
        column: args.query_prompt if column == "anchor" else args.document_prompt
        for column in dataset.column_names
        if column != "label"
    }
    routes = {column: "query" if column == "anchor" else "document" for column in prompts}

    return SparseEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        router_mapping=routes if args.query_model else None,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=int(args.max_steps * args.warmup_ratio),
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler,
        max_grad_norm=args.max_grad_norm,
        bf16=args.bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={column: prompt for column, prompt in prompts.items() if prompt} or None,
        dataloader_drop_last=True,
        logging_steps=logging_steps(args),
        # Let a loss that is not finite reach the log, where the guard sees it; training is the same.
        logging_nan_inf_filter=not watches(args),
        save_strategy="steps",
        save_steps=max(1, args.max_steps // 10),
        save_total_limit=checkpoints_kept(args, alarm),
        report_to="none",
        seed=args.seed,
        use_cpu=args.device == "cpu",
    )


def _train(
    model: SparseEncoder,
    dataset: Dataset,
    args: argparse.Namespace,
    out: Path,
    alarm: dict[str, Any] | None,
) -> dict[str, Any]:
    """Train, resuming from the last checkpoint in ``out`` if there is one, and report how it went.

    ``divergence_alarm`` is the alarm recorded in ``out`` at the end, from this start or an earlier one; the
    guard's own report finds an earlier alarm only if its present settings raise it again from the log.
    """
    loss, callbacks = build_loss(model, args)
    guard = build_guard(args, out)
    trainer = SparseEncoderTrainer(
        model=model,
        args=_training_arguments(args, dataset, out, alarm),
        train_dataset=dataset,
        loss=loss,
        callbacks=[
            SpladeRegularizerWeightSchedulerCallback(loss, "quadratic", warmup_ratio=args.regularizer_warmup_ratio),
            *callbacks,
            *([guard] if guard else []),
        ],
    )

    checkpoints = out / "checkpoints"
    resume = checkpoints.is_dir() and any(path.name.startswith("checkpoint-") for path in checkpoints.iterdir())
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=True if resume else None)

    return {
        "resumed": resume,
        "train_seconds": time.perf_counter() - started,
        "train_rows": len(dataset),
        "train_log": [entry for entry in trainer.state.log_history if "loss" in entry],
        "divergence_guard": guard.report() if guard else None,
        "divergence_alarm": earlier_alarm(out),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Train and evaluate; returns what is written to ``results.json``."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check_options(args, out)
    alarm = earlier_alarm(out)
    refuse_stopped(args, out, alarm)
    dataset = _training_dataset(args)
    model = build_model(args, documents=dataset["positive"], queries=dataset["anchor"])
    record_options(args, out)

    if args.diagnose_only and not args.diagnose:
        raise SystemExit("--diagnose-only needs --diagnose ROWS.")
    if args.diagnose:
        diagnostics = diagnose(model, dataset, args)
        _write_json(out / "diagnostics.json", diagnostics)
        print(json.dumps({"diagnostics": diagnostics}, ensure_ascii=False), flush=True)
        if args.diagnose_only:
            return {"diagnostics": diagnostics}

    if args.lora_rank > 0:
        add_lora(model, args)

    result = settings(model, args)
    result["before"] = _before(model, args, out)
    result |= _train(model, dataset, args, out, alarm)

    model.eval()
    result["after"] = evaluate(model, args, prefix="eval-", seed=args.seed)
    print(json.dumps({"after": summary(result["after"])}, ensure_ascii=False), flush=True)

    model.save(str(out / "model"))
    _write_json(out / "results.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    run(build_parser().parse_args(argv))
