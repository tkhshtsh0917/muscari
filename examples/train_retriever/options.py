"""Command-line options of the retriever recipe; ``@FILE`` reads options from a recipe file."""

from __future__ import annotations

import argparse
import shlex

from muscari.evaluation.options import add_evaluation_arguments

from .guard import add_guard_arguments
from .options_training import add_data_arguments, add_training_arguments


class RecipeParser(argparse.ArgumentParser):
    """Reads ``@FILE`` arguments from a recipe: any number of options per line, ``#`` starts a comment."""

    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        return shlex.split(arg_line, comments=True)


def _add_head_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head", choices=["sae", "vocab", "mlm"], required=True)
    parser.add_argument(
        "--sae", help="directory or Hugging Face Hub repository of an exported SAE; required for --head sae"
    )
    parser.add_argument("--trainable-sae", action="store_true", help="train the SAE encoder with the transformer")
    parser.add_argument("--sae-k", type=int, help="--head sae: latents kept per token; default: the SAE's own k")
    parser.add_argument(
        "--sae-saturation",
        choices=["log1p", "none"],
        default="log1p",
        help="--head sae: log(1 + x) on the kept activations as in SPLADE, or none as in SlideOn",
    )
    parser.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="--head sae on a decoder language model: let every token attend to the whole text, as SPLARE does"
        " (experimental)",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="train low-rank adapters of this rank instead of the encoder's weights (SPLARE: 64); needs peft (experimental)",
    )
    parser.add_argument("--lora-alpha", type=float, help="scale of the adapters; default: the rank (experimental)")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="dropout of the adapters (experimental)")
    parser.add_argument(
        "--lora-targets",
        nargs="+",
        metavar="MODULE",
        help="modules that get an adapter; default: peft's choice (experimental)",
    )
    parser.add_argument(
        "--sae-masked-latents",
        type=int,
        nargs="+",
        default=[],
        metavar="LATENT",
        help="--head sae: latents that are always zero in the output, for example ones active in most texts",
    )
    parser.add_argument(
        "--sae-latent-gate",
        action="store_true",
        help="--head sae: train a non-negative factor per latent on the pooled weights, as in SlideOn",
    )
    parser.add_argument("--shift", default="0", help='--head vocab: logit shift theta, or "auto"')
    parser.add_argument("--shift-quantile", type=float, default=0.999, help="quantile that auto takes")
    parser.add_argument("--shift-texts", type=int, default=256, help="training documents auto samples")
    parser.add_argument("--fan-out", type=int, help="--head vocab: logits kept per token; default: all")
    parser.add_argument(
        "--probability-threshold",
        type=float,
        help="--head vocab: normalise each token's logits and keep entries above this probability (ours, experimental)",
    )
    parser.add_argument(
        "--logit-temperature", type=float, default=1.0, help="divides the logits before that (experimental)"
    )
    parser.add_argument(
        "--energy", type=float, default=0.0, help="share of the token's log-sum-exp added back (experimental)"
    )
    parser.add_argument(
        "--energy-center", default="auto", help='subtracted from the log-sum-exp, or "auto" (experimental)'
    )
    parser.add_argument("--no-saturate", action="store_true", help="--head vocab: pool ReLU(x), not log(1 + ReLU(x))")
    parser.add_argument(
        "--capacity",
        type=float,
        help="--head vocab: largest share of the texts an entry should appear in (ours, experimental)",
    )
    parser.add_argument(
        "--capacity-rate", type=float, default=0.25, help="how fast the biases that hold it move (experimental)"
    )
    parser.add_argument(
        "--capacity-window", type=int, default=2000, help="texts the running shares remember (experimental)"
    )
    parser.add_argument(
        "--pool-special-tokens",
        action="store_true",
        help="pool the special tokens too, as SPLADE, SAE-SPLADE and the released SPARSEUP model do",
    )
    parser.add_argument(
        "--fold-vocabulary",
        action="store_true",
        help="--head vocab: merge entries that differ in case or word-boundary marker, as SPARSEUP does",
    )
    parser.add_argument(
        "--noise-tokens",
        choices=["off", "mask", "penalty"],
        default="off",
        help="--head vocab or mlm: what to do with punctuation, symbols, byte fallbacks and special tokens. "
        "mask (vocab only) removes them from every vector, as the Shizuku vocabulary models do; "
        "penalty adds their weights to the loss, as YAST does",
    )
    parser.add_argument("--noise-penalty-weight", type=float, default=1.0, help="weight of the penalty (YAST: 1.0)")
    parser.add_argument("--noise-single-ascii", action="store_true", help="count single ASCII letters and digits")
    parser.add_argument("--noise-extra", nargs="+", default=[], metavar="TOKEN", help="further vocabulary entries")
    parser.add_argument(
        "--head-divisor",
        type=float,
        default=1.0,
        help="--head vocab or mlm: divide the head's projection by this before training (Jang et al.: 2 to 16)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = RecipeParser(description=__doc__.split("\n", 1)[0], fromfile_prefix_chars="@", allow_abbrev=False)
    _add_head_arguments(parser)
    parser.add_argument("--model", help="encoder; default for --head sae: the base model recorded with the SAE")
    parser.add_argument(
        "--query-model",
        help="a second, usually smaller encoder for queries (efficient SPLADE); it must share the tokenizer of --model",
    )
    parser.add_argument("--out-dir", required=True, help="output directory")
    parser.add_argument("--query-prompt", default="", help="prompt the encoder expects for queries")
    parser.add_argument("--document-prompt", default="", help="prompt the encoder expects for documents")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--device", help="default: chosen by Sentence Transformers")

    add_data_arguments(parser)
    add_training_arguments(parser)
    add_guard_arguments(parser)
    add_evaluation_arguments(parser, prefix="eval-")
    return parser
