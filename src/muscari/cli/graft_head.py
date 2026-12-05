"""``muscari graft-head``: put the language-model head of one checkpoint on the encoder of another."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..heads.mlm import graft_head, head_norms, rescale_head
from .options import command_parser


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser(
        "graft-head",
        "Save a masked-language model with the encoder of one checkpoint and the head of another.",
    )
    parser.add_argument("--backbone", required=True, help="checkpoint whose encoder weights are kept")
    parser.add_argument("--head-from", required=True, help="masked-language model whose head is used")
    parser.add_argument("--divisor", type=float, default=1.0, help="divide the head's projection by this afterwards")
    parser.add_argument("--out-dir", required=True, help="directory for the model")
    return parser


def run(args: argparse.Namespace) -> None:
    """Graft, optionally rescale, and save the model with the tokenizer of the backbone."""
    from transformers import AutoTokenizer

    model = graft_head(args.backbone, args.head_from)
    rescale_head(model, args.divisor)

    model.save_pretrained(args.out_dir)
    AutoTokenizer.from_pretrained(args.backbone).save_pretrained(args.out_dir)
    print(json.dumps({"out": Path(args.out_dir).name, "divisor": args.divisor, **head_norms(model)}))
