"""Options of ``muscari train-sae``."""

from __future__ import annotations

import argparse

from .options import add_data_arguments, add_encoder_arguments, command_parser


class _DefaultsHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows an option's default, except where there is none or the help already says it."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default is None or "default" in (action.help or ""):
            return action.help or ""

        return super()._get_help_string(action) or ""


def _add_sae_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("SAE")
    group.add_argument("--num-latents", type=int, default=65_536)
    group.add_argument("--k", type=int, default=16)
    group.add_argument("--total-tokens", type=int, default=1_000_000_000)
    group.add_argument("--batch-tokens", type=int, default=8192)
    group.add_argument("--buffer-tokens", type=int, default=524_288, help="shuffle buffer size in tokens")
    group.add_argument("--lr", type=float, default=5e-4)
    group.add_argument("--warmup-frac", type=float, default=0.05)
    group.add_argument("--dead-after-tokens", type=int, default=10_000_000)
    group.add_argument("--amp", action="store_true", help="bf16 autocast for the SAE (CUDA)")
    group.add_argument(
        "--normalize-inputs",
        action="store_true",
        help="scale every activation to unit length before the SAE; recorded in the SAE and applied wherever it is used",
    )


def _add_trainer_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("topk trainer")
    group.add_argument("--aux-k", type=int, default=256)
    group.add_argument("--aux-coef", type=float, default=1 / 32)
    group.add_argument("--adam-eps", type=float, default=1e-8)
    group.add_argument("--log-every", type=int, default=100, help="steps between log records")
    group.add_argument("--checkpoint-every", type=int, default=0, help="steps between checkpoints; 0 disables")
    group.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")

    group = parser.add_argument_group("saelens trainer")
    group.add_argument("--architecture", choices=["topk", "batchtopk"], default="topk")
    group.add_argument("--aux-loss-coefficient", type=float, default=1.0)
    group.add_argument("--zero-b-dec", action="store_true", help="start b_dec at zero as stock SAELens does")
    group.add_argument("--wandb", action="store_true", help="log SAELens metrics to Weights & Biases")


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser(
        "train-sae",
        "Train an SAE on an encoder's token activations, export it and evaluate it on held-out texts.",
        formatter_class=_DefaultsHelpFormatter,
    )
    parser.add_argument("--trainer", choices=["topk", "saelens"], required=True, help="saelens is experimental")
    parser.add_argument("--out-dir", required=True, help="output directory")
    add_encoder_arguments(parser, for_training=True)
    add_data_arguments(parser, for_training=True)

    parser.add_argument("--holdout-pct", type=float, default=5.0, help="percent of distinct texts held out")
    parser.add_argument(
        "--eval-tokens",
        type=int,
        help="held-out tokens to evaluate; default: max(200000, 32 * latents)",
    )
    _add_sae_arguments(parser)
    _add_trainer_arguments(parser)
    return parser
