"""Measure, before training, the quantities the settings of the recipe act on."""

from __future__ import annotations

import argparse
from typing import Any

import torch
from datasets import Dataset
from sentence_transformers.sparse_encoder import SparseEncoder

from muscari.evaluation.diagnostics import contrastive_report, head_report, logit_report, teacher_report
from muscari.heads import VocabularyPooling, head_norms, head_of, route_modules


def diagnose(model: SparseEncoder, dataset: Dataset, args: argparse.Namespace) -> dict[str, Any]:
    """The measurements of ``muscari.evaluation.diagnostics`` on the first ``--diagnose`` training rows."""
    rows = dataset.select(range(min(args.diagnose, len(dataset))))
    queries, positives = list(rows["anchor"]), list(rows["positive"])
    report: dict[str, Any] = {"rows": len(rows), "head": head_report(model, queries, positives)}
    if args.head != "sae":
        report["projection"] = head_norms(route_modules(model, "document")[0])
    if isinstance(head_of(model, "document"), VocabularyPooling):
        report["logits"] = logit_report(model, positives, seed=args.seed)
    scales = sorted({1.0, 0.5, 0.2, 0.1, 0.05, args.loss_scale}, reverse=True)
    report["contrastive"] = contrastive_report(model, queries, positives, scales=scales, batch_size=args.batch_size)
    if "label" in rows.column_names:
        labels = torch.tensor(rows["label"], dtype=torch.float64)
        temperatures = sorted({0.5, 1.0, 2.0, 5.0, args.teacher_temperature})
        report["teacher"] = teacher_report(labels[:, 0], labels[:, 1:], temperatures=temperatures)
    return report
