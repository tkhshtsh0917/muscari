"""Options of the training data, the loss and the schedule of the retriever recipe."""

from __future__ import annotations

import argparse

from muscari.training.caps import parse_cap


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("training data")
    source = group.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset id")
    source.add_argument("--data-files", nargs="+", help="local .jsonl, .parquet or .csv files")
    group.add_argument("--subsets", nargs="*", help="dataset configurations to concatenate")
    group.add_argument("--split", default="train")
    group.add_argument("--query-column", default="query")
    group.add_argument("--positive-column", default="positive")
    group.add_argument("--negative-column", help="column with one hard negative or a list of them")
    group.add_argument("--negatives", type=int, default=1, help="hard negatives used per query")
    group.add_argument("--positive-score-column", help="column with the teacher's score of the positive")
    group.add_argument("--negative-score-column", help="column with the teacher's scores of the negatives, in order")
    group.add_argument(
        "--teacher-probabilities",
        action="store_true",
        help="the teacher's scores are probabilities; they are turned into logits before the distillation",
    )
    group.add_argument(
        "--exclude-queries",
        nargs="+",
        help="files with one query per line; training rows with such a query (after NFKC) are dropped",
    )


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("training")
    group.add_argument("--max-steps", type=int, default=1000)
    group.add_argument("--batch-size", type=int, default=32)
    group.add_argument("--learning-rate", type=float, default=2e-5)
    group.add_argument("--warmup-ratio", type=float, default=0.05)
    group.add_argument(
        "--lr-scheduler", default="linear", help="schedule after the warmup: linear, cosine, constant_with_warmup"
    )
    group.add_argument("--max-grad-norm", type=float, default=1.0, help="gradient clipping; 0 turns it off")
    group.add_argument(
        "--gradient-accumulation",
        type=int,
        default=1,
        help="batches per optimisation step; in-batch negatives still come from one batch",
    )
    group.add_argument("--weight-decay", type=float, default=0.01)
    group.add_argument("--regularizer-weight", type=float, default=3.33e-5, help="FLOPS weight for both sides")
    group.add_argument(
        "--query-regularizer",
        choices=["flops", "l1"],
        default="flops",
        help="l1 penalises every query weight alike, which shortens queries (efficient SPLADE, YAST)",
    )
    group.add_argument(
        "--document-regularizer",
        choices=["flops", "l1"],
        default="flops",
        help="l1 for the documents too, as the first Japanese SPLADE model of YAST",
    )
    group.add_argument("--query-regularizer-weight", type=float, help="default: --regularizer-weight")
    group.add_argument("--document-regularizer-weight", type=float, help="default: --regularizer-weight")
    group.add_argument("--regularizer-warmup-ratio", type=float, default=0.3, help="share of steps over which it rises")
    group.add_argument("--loss-scale", type=float, default=1.0, help="factor on the scores inside the contrastive loss")
    group.add_argument(
        "--loss-scale-end",
        type=float,
        help="deprecated, goes in muscari 2.0: move the factor from --loss-scale to this value during training, "
        "geometrically; default: constant",
    )
    group.add_argument(
        "--loss-scale-warmup-ratio",
        type=float,
        default=1.0,
        help="deprecated with --loss-scale-end: share of the steps over which the factor moves",
    )
    group.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="weight of the plain KL divergence to the teacher's scores, added to the contrastive loss; 0 turns it off",
    )
    group.add_argument(
        "--student-temperature",
        type=float,
        help="divides the model's scores in the KL; default: 1 / --loss-scale, the factor of the contrastive loss",
    )
    group.add_argument("--teacher-temperature", type=float, default=1.0, help="divides the teacher's scores in the KL")
    group.add_argument(
        "--margin-mse-weight",
        type=float,
        default=0.0,
        help="weight of MarginMSE to the teacher's score differences (SPLADE-v3, SAE-SPLADE: 0.05 next to KL 1)",
    )
    group.add_argument(
        "--soft-label-weight",
        type=float,
        default=0.0,
        help="weight of the cross-entropy against the teacher's probabilities used as soft labels (YAST: 1.0)",
    )
    group.add_argument(
        "--contrastive-weight",
        type=float,
        default=1.0,
        help="weight of the in-batch contrastive loss; 0 trains on the teacher's scores alone",
    )
    group.add_argument(
        "--load-balance-weight",
        type=float,
        default=0.0,
        help="--head sae: weight of the head's load-balance term, which spreads tokens over the latents "
        "(SlideOn: 0.01); not available with --mini-batch-size",
    )
    group.add_argument(
        "--train-caps",
        nargs="+",
        type=parse_cap,
        metavar="CAP",
        help="compute the loss under each of these caps, 'full' or QUERY/DOCUMENT, and add the results up "
        "(Matryoshka training over caps); default: the uncapped vectors only",
    )
    group.add_argument(
        "--train-cap-weights",
        nargs="+",
        type=float,
        metavar="WEIGHT",
        help="one weight per cap of --train-caps; default: the mean",
    )
    group.add_argument(
        "--mini-batch-size",
        type=int,
        help="encode the batch in pieces of this size with GradCache (CachedSpladeLoss); same gradients",
    )
    group.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="bfloat16 autocast (CUDA); it lowered the result of the SAE head clearly in one comparison",
    )
    group.add_argument("--seed", type=int, default=42)
    group.add_argument(
        "--diagnose",
        type=int,
        default=0,
        metavar="ROWS",
        help="before training, measure on this many training rows how dense the head is, what the contrastive "
        "loss is at several scales and how spread the teacher's scores are; written to diagnostics.json",
    )
    group.add_argument("--diagnose-only", action="store_true", help="stop after --diagnose")
