"""Options and helpers shared by the SAE commands."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from ..data import TextColumn, prompt_of_kind
from ..encoding import EncoderActivationSource


def command_parser(name: str, description: str | None = None, **kwargs: Any) -> argparse.ArgumentParser:
    """The parser of ``muscari <name>``."""
    return argparse.ArgumentParser(prog=f"muscari {name}", description=description, allow_abbrev=False, **kwargs)


def add_encoder_arguments(parser: argparse.ArgumentParser, *, for_training: bool) -> None:
    group = parser.add_argument_group("encoder")
    group.add_argument("--model", required=for_training, help="Hugging Face Hub id or local directory of the encoder")
    group.add_argument("--revision", help="model revision on the Hub")
    group.add_argument("--layer", type=int, help="hidden_states index; default: last_hidden_state")
    group.add_argument("--max-seq-length", type=int, default=1024 if for_training else None)
    group.add_argument("--text-batch-size", type=int, default=64, help="texts per encoder forward pass")
    group.add_argument("--include-prompt", action="store_true", help="also use the tokens of the prompt")
    group.add_argument("--encoder-amp", action="store_true", help="run the encoder under bf16 autocast (CUDA)")
    group.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 or mps")


def add_data_arguments(parser: argparse.ArgumentParser, *, for_training: bool) -> None:
    group = parser.add_argument_group("data")
    source = group.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset id")
    source.add_argument("--data-files", nargs="+", help="local .jsonl, .parquet, .csv or .txt files")

    group.add_argument("--subsets", nargs="*", help="dataset configurations to concatenate")
    group.add_argument("--split", default="train", help="dataset split to read")
    group.add_argument(
        "--columns",
        nargs="+",
        required=for_training,
        help=(
            "columns to read, as name, name=prompt or name:label=prompt; .txt files provide the column 'text'. "
            "Statistics are grouped by prompt, or by label where one is given"
        ),
    )
    group.add_argument("--min-chars", type=int, default=1, help="skip texts shorter than this")
    group.add_argument("--seed", type=int, default=42, help="seed for row order, shuffling and initialisation")


def build_source(
    args: argparse.Namespace,
    *,
    model: str,
    columns: Sequence[TextColumn],
    max_seq_length: int,
    layer: int | None,
    include_prompt: bool,
) -> EncoderActivationSource:
    """The activation source the encoder options describe, with the prompts of ``columns``."""
    try:
        prompts = prompt_of_kind(columns)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    return EncoderActivationSource.from_pretrained(
        model,
        revision=args.revision,
        max_seq_length=max_seq_length,
        text_batch_size=args.text_batch_size,
        layer=layer,
        include_prompt=include_prompt,
        prompts=prompts,
        device=args.device,
        amp_dtype=torch.bfloat16 if args.encoder_amp else None,
    )


def print_json(record: dict[str, Any]) -> None:
    print(json.dumps(record, ensure_ascii=False), flush=True)


def write_result(result: dict[str, Any], out: str | None) -> None:
    """Print ``result`` as indented JSON and, with ``out``, write it there too."""
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")

    print(text, flush=True)
