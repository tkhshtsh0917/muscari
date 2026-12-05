"""Open an exported SAE with its encoder and texts, taking omitted settings from its config."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from ..data import TextColumn, iter_texts, load_rows, public_name
from ..encoding import EncoderActivationSource
from ..sae import ExportedSAE, load_sae, read_config, resolve_sae_dir
from .options import build_source
from .sae_metrics import default_eval_tokens


@dataclass
class OpenedSAE:
    """An exported SAE with the encoder and the texts the command line selected for it."""

    sae: ExportedSAE
    source: EncoderActivationSource
    model: str
    part: str
    holdout_pct: float
    eval_tokens: int
    texts: Callable[[], Iterator[tuple[str, str]]]


def recorded_layer(args: argparse.Namespace, config: dict[str, Any]) -> int | None:
    """``--layer``, or else the layer the SAE records; ``None`` for ``last_hidden_state``."""
    if args.layer is not None:
        return int(args.layer)

    recorded = config.get("layer", "last_hidden_state")
    return None if recorded == "last_hidden_state" else int(recorded)


def recorded_model(args: argparse.Namespace, config: dict[str, Any]) -> str:
    model = args.model or config.get("base_model")
    if model is None:
        raise SystemExit("--model is required: the SAE config records no base model.")

    return str(model)


def _same_data(args: argparse.Namespace, config: dict[str, Any]) -> bool:
    """Whether the data given on the command line is the data the SAE was trained on."""
    if args.data_files:
        return [public_name(name) for name in args.data_files] == config.get("dataset")

    return args.dataset == config.get("dataset") and (args.subsets or None) == (config.get("subsets") or None)


def _columns(args: argparse.Namespace, config: dict[str, Any]) -> list[TextColumn]:
    if args.columns:
        return [TextColumn.parse(spec) for spec in args.columns]

    if config.get("columns"):
        labels = config.get("labels") or {}
        return [TextColumn(name, prompt, labels.get(name)) for name, prompt in config["columns"].items()]

    raise SystemExit("--columns is required: the SAE config records no columns.")


def open_sae(args: argparse.Namespace) -> OpenedSAE:
    """Load an exported SAE, its encoder and the text stream, filling omitted settings from its config."""
    sae_dir = resolve_sae_dir(args.sae)
    config = read_config(sae_dir)
    model = recorded_model(args, config)
    columns = _columns(args, config)

    holdout_pct = args.holdout_pct if args.holdout_pct is not None else float(config.get("holdout_pct", 0.0))
    # Held-out texts only make sense for the data the SAE was trained on; other data is all new.
    part = args.holdout_part or ("holdout" if holdout_pct > 0 and _same_data(args, config) else "all")

    rows = load_rows(
        dataset=args.dataset,
        subsets=args.subsets,
        data_files=args.data_files,
        split=args.split,
        column_names=[column.name for column in columns],
        seed=args.seed,
    )
    source = build_source(
        args,
        model=model,
        columns=columns,
        max_seq_length=args.max_seq_length or int(config.get("max_seq_length", 1024)),
        layer=recorded_layer(args, config),
        include_prompt=args.include_prompt or bool(config.get("include_prompt", False)),
    )

    def texts() -> Iterator[tuple[str, str]]:
        return iter_texts(rows, columns, holdout_pct=holdout_pct, split=part, min_chars=args.min_chars)

    eval_tokens = default_eval_tokens(int(config["num_latents"])) if args.eval_tokens is None else args.eval_tokens
    return OpenedSAE(load_sae(sae_dir, source.device), source, model, part, holdout_pct, eval_tokens, texts)
