"""The settings of a run, recorded in ``results.json`` next to its results."""

from __future__ import annotations

import argparse
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder

from muscari.data import public_name
from muscari.heads import head_of
from muscari.training.caps import cap_label

from .loss import regularizer_weights

# Options recorded as they were given.
RECORDED = (
    "head",
    "bidirectional",
    "lora_rank",
    "head_divisor",
    "noise_tokens",
    "query_regularizer",
    "document_regularizer",
    "max_steps",
    "batch_size",
    "mini_batch_size",
    "gradient_accumulation",
    "learning_rate",
    "loss_scale",
    "loss_scale_end",
    "loss_scale_warmup_ratio",
    "distill_weight",
    "margin_mse_weight",
    "soft_label_weight",
    "contrastive_weight",
    "lr_scheduler",
    "student_temperature",
    "teacher_temperature",
    "load_balance_weight",
    "train_cap_weights",
    "bf16",
    "seed",
)


def settings(model: SparseEncoder, args: argparse.Namespace) -> dict[str, Any]:
    """The options of the run, the head's own config and the size of what is trained."""
    query_weight, document_weight = regularizer_weights(args)
    recorded = {name: getattr(args, name) for name in RECORDED}

    return {
        **recorded,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "head_config": head_of(model, "document").get_config_dict(),
        "query_model": public_name(args.query_model) if args.query_model else None,
        "query_regularizer_weight": query_weight,
        "document_regularizer_weight": document_weight,
        "train_caps": [cap_label(cap) for cap in args.train_caps] if args.train_caps else None,
    }
