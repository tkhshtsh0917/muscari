"""The loss of the retriever recipe: contrastive, distillation, caps, penalties and regularisers."""

from __future__ import annotations

import argparse
from typing import Any

import torch
from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.losses import (
    CachedSpladeLoss,
    SparseMultipleNegativesRankingLoss,
    SpladeLoss,
)
from transformers import TrainerCallback

from muscari.training.losses import (
    ContrastiveWithDistillation,
    L1Regularizer,
    LoadBalancedSpladeLoss,
    MatryoshkaCaps,
    TokenPenalty,
)
from muscari.training.schedules import LossScaleSchedule, WeightWarmup

from .model import noise_dimensions


def uses_teacher(args: argparse.Namespace) -> bool:
    """Whether a term of the loss reads the teacher's scores."""
    return bool(args.distill_weight > 0 or args.margin_mse_weight > 0 or args.soft_label_weight > 0)


def regularizer_weights(args: argparse.Namespace) -> tuple[float, float]:
    """FLOPS weights ``(query, document)``; each side falls back to ``--regularizer-weight``."""
    query, document = args.query_regularizer_weight, args.document_regularizer_weight
    return (
        args.regularizer_weight if query is None else query,
        args.regularizer_weight if document is None else document,
    )


def _base_loss(model: SparseEncoder, args: argparse.Namespace) -> tuple[torch.nn.Module, Any]:
    """The base loss of ``SpladeLoss`` before any wrapper, and the loss whose ``scale`` a schedule moves.

    With a teacher the second is the combined loss, whose ``scale`` moves the student temperature of
    the KL part along with the contrastive scale unless ``--student-temperature`` fixes it.
    """
    contrastive = SparseMultipleNegativesRankingLoss(model, scale=args.loss_scale)
    if not uses_teacher(args):
        return contrastive, contrastive

    base = ContrastiveWithDistillation(
        model,
        scale=args.loss_scale,
        distill_weight=args.distill_weight,
        student_temperature=args.student_temperature,
        teacher_temperature=args.teacher_temperature,
        contrastive_weight=args.contrastive_weight,
        margin_mse_weight=args.margin_mse_weight,
        soft_label_weight=args.soft_label_weight,
    )
    return base, base


def _regularizers(model: SparseEncoder, args: argparse.Namespace) -> dict[str, Any]:
    query_weight, document_weight = regularizer_weights(args)
    regularizers: dict[str, Any] = {
        "document_regularizer_weight": document_weight,
        "query_regularizer_weight": query_weight,
    }
    if args.query_regularizer == "l1":
        regularizers["query_regularizer"] = L1Regularizer(model)
    if args.document_regularizer == "l1":
        regularizers["document_regularizer"] = L1Regularizer(model)

    return regularizers


def _splade_loss(model: SparseEncoder, base: torch.nn.Module, args: argparse.Namespace) -> SpladeLoss:
    regularizers = _regularizers(model, args)

    if args.load_balance_weight > 0:
        if args.head != "sae" or args.mini_batch_size:
            raise SystemExit("--load-balance-weight needs --head sae and cannot be combined with --mini-batch-size.")
        return LoadBalancedSpladeLoss(model, base, load_balance_weight=args.load_balance_weight, **regularizers)

    if args.mini_batch_size:
        return CachedSpladeLoss(model, base, **regularizers, mini_batch_size=args.mini_batch_size)

    return SpladeLoss(model, base, **regularizers)


def build_loss(model: SparseEncoder, args: argparse.Namespace) -> tuple[SpladeLoss, list[TrainerCallback]]:
    """The loss the options describe, and the callbacks that move its weights during training."""
    base, scaled = _base_loss(model, args)
    callbacks: list[TrainerCallback] = []

    if args.noise_tokens == "penalty":
        if args.head == "sae":
            raise SystemExit("--noise-tokens needs --head vocab or mlm.")
        base = TokenPenalty(base, noise_dimensions(model, args), args.noise_penalty_weight)
        if args.regularizer_warmup_ratio > 0:
            callbacks.append(WeightWarmup(base, "factor", args.regularizer_warmup_ratio))

    if args.train_caps:
        base = MatryoshkaCaps(base, args.train_caps, args.train_cap_weights)
    if args.loss_scale_end is not None:
        callbacks.append(LossScaleSchedule(scaled, args.loss_scale, args.loss_scale_end, args.loss_scale_warmup_ratio))

    return _splade_loss(model, base, args), callbacks
