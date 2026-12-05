"""``muscari inspect-sae``: list, for every latent, how often it fires and on which tokens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..analysis import latent_statistics
from ..data import SPLITS
from .opened import open_sae
from .options import add_data_arguments, add_encoder_arguments, command_parser


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser(
        "inspect-sae",
        "List what each latent of an exported SAE responds to. "
        "Encoder settings that are omitted are taken from its sae_config.json.",
    )
    parser.add_argument(
        "--sae", required=True, help="directory or Hub repository with sae.safetensors and sae_config.json"
    )
    parser.add_argument("--out", help="JSON Lines file to write; default: latents.jsonl next to a local SAE")
    parser.add_argument("--top-tokens", type=int, default=10, help="tokens listed per latent")
    parser.add_argument("--show", type=int, default=20, help="most frequent latents printed")
    add_encoder_arguments(parser, for_training=False)
    add_data_arguments(parser, for_training=False)

    parser.add_argument("--holdout-pct", type=float, help="default: the value recorded with the SAE")
    parser.add_argument("--holdout-part", choices=SPLITS, help="default: holdout for the training data, else all")
    parser.add_argument("--eval-tokens", type=int, help="tokens to look at; default: max(200000, 32 * latents)")
    return parser


def _print_table(records: list[dict[str, Any]], show: int) -> None:
    header = f"{'latent':>7} {'tokens':>7} {'texts':>7} {'first':>6} {'last':>6}"
    print(f"{header}  top tokens (share of the latent's firings)")

    for record in records[:show]:
        tokens = "  ".join(f"{entry['token']} {entry['share']:.0%}" for entry in record["top_tokens"][:5])
        print(
            f"{record['latent']:>7} {record['frequency']:>7.2%} {record['text_frequency']:>7.2%}"
            f" {record['first_token_share']:>6.0%} {record['last_token_share']:>6.0%}  {tokens}"
        )


def _default_out(sae: str) -> Path:
    """``latents.jsonl`` next to a local SAE, or in the working directory for one from the Hub."""
    return Path(sae) / "latents.jsonl" if Path(sae).is_dir() else Path("latents.jsonl")


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run ``inspect-sae`` and return one record per latent, most frequent first."""
    opened = open_sae(args)
    tokenizer = opened.source.tokenizer
    texts = opened.source.collect_texts(opened.texts(), opened.eval_tokens)
    records = latent_statistics(opened.sae, texts, top_n=args.top_tokens)

    for record in records:
        ids = [entry["token_id"] for entry in record["top_tokens"]]
        for entry, token in zip(record["top_tokens"], tokenizer.convert_ids_to_tokens(ids), strict=True):
            entry["token"] = token

    out = Path(args.out) if args.out else _default_out(args.sae)
    out.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")

    _print_table(records, args.show)
    print(f"wrote {len(records)} latents to {out.name}", file=sys.stderr, flush=True)
    return records
