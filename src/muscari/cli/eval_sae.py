"""``muscari eval-sae``: measure an exported SAE on any texts, optionally with the MLM loss recovered."""

from __future__ import annotations

import argparse
import itertools
from typing import Any

from ..analysis import load_masked_lm, mlm_loss_recovered
from ..data import SPLITS
from .opened import OpenedSAE, open_sae
from .options import add_data_arguments, add_encoder_arguments, command_parser, write_result
from .sae_metrics import evaluate_by_kind


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser(
        "eval-sae",
        "Evaluate an exported SAE on texts. Encoder settings that are omitted are taken from its sae_config.json.",
    )
    parser.add_argument(
        "--sae", required=True, help="directory or Hub repository with sae.safetensors and sae_config.json"
    )
    parser.add_argument("--out", help="also write the metrics to this JSON file")
    add_encoder_arguments(parser, for_training=False)
    add_data_arguments(parser, for_training=False)

    parser.add_argument("--holdout-pct", type=float, help="default: the value recorded with the SAE")
    parser.add_argument(
        "--holdout-part", choices=SPLITS, help="default: holdout if a holdout percentage is set, else all"
    )
    parser.add_argument("--eval-tokens", type=int, help="default: max(200000, 32 * latents)")
    parser.add_argument(
        "--mlm-texts",
        type=int,
        default=0,
        help=(
            "also measure the masked-language-model loss recovered on this many texts; "
            "the encoder must still have its language-model head"
        ),
    )
    parser.add_argument("--mlm-probability", type=float, default=0.15, help="share of content tokens masked")
    return parser


def _mlm(opened: OpenedSAE, args: argparse.Namespace) -> dict[str, Any]:
    if opened.source.layer is not None:
        raise SystemExit("--mlm-texts needs an SAE trained on last_hidden_state.")

    try:
        masked_lm = load_masked_lm(opened.model, revision=args.revision)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    texts = list(itertools.islice(opened.texts(), args.mlm_texts))
    recovered = mlm_loss_recovered(
        opened.sae,
        masked_lm,
        opened.source,
        texts,
        mask_probability=args.mlm_probability,
        seed=args.seed,
    )
    return {"mask_probability": args.mlm_probability, **recovered}


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``eval-sae`` and return the metrics."""
    opened = open_sae(args)
    texts = opened.source.collect_texts(opened.texts(), opened.eval_tokens)

    metrics: dict[str, Any] = {"part": opened.part, "holdout_pct": opened.holdout_pct}
    metrics.update(evaluate_by_kind(opened.sae, texts))
    if args.mlm_texts > 0:
        metrics["mlm"] = _mlm(opened, args)

    write_result(metrics, args.out)
    return metrics
