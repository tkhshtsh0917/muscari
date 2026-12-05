"""What ``train-sae`` sets up before either trainer runs: data, encoder, held-out texts and provenance."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .. import __version__
from ..data import TextColumn, iter_texts, load_rows, public_name, repeat_texts
from ..devices import resolve_device
from ..encoding import EncodedText, EncoderActivationSource, unit_length
from .options import build_source
from .sae_metrics import default_eval_tokens


@dataclass
class TrainingRun:
    """One ``train-sae`` run: the options, the encoder, the texts and what the SAE config records."""

    args: argparse.Namespace
    out: Path
    device: torch.device
    columns: list[TextColumn]
    rows: Any
    source: EncoderActivationSource
    eval_texts: list[EncodedText] | None = None
    epochs_started: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)

    def texts(self, split: str) -> Iterator[tuple[str, str]]:
        return iter_texts(
            self.rows,
            self.columns,
            holdout_pct=self.args.holdout_pct,
            split=split,
            min_chars=self.args.min_chars,
        )

    def training_texts(self) -> Iterator[tuple[str, str]]:
        """The training texts, epoch after epoch, counting the epochs started."""

        def epoch() -> Iterator[tuple[str, str]]:
            self.epochs_started += 1
            return self.texts("train")

        return repeat_texts(epoch)

    def prepared(self, batches: Iterator[torch.Tensor]) -> Iterator[torch.Tensor]:
        return unit_length(batches) if self.args.normalize_inputs else batches


def _provenance(args: argparse.Namespace, columns: list[TextColumn]) -> dict[str, Any]:
    provenance = {
        "muscari_version": __version__,
        "base_model": public_name(args.model),
        "revision": args.revision,
        "layer": "last_hidden_state" if args.layer is None else args.layer,
        "dataset": [public_name(name) for name in args.data_files] if args.data_files else args.dataset,
        "subsets": None if args.data_files else args.subsets,
        "split": args.split,
        "columns": {column.name: column.prompt for column in columns},
        "labels": {column.name: column.label for column in columns if column.label is not None},
        "include_prompt": args.include_prompt,
        "max_seq_length": args.max_seq_length,
        "holdout_pct": args.holdout_pct,
        "seed": args.seed,
    }
    if args.normalize_inputs:
        provenance["normalize_inputs"] = True

    return provenance


def start_run(args: argparse.Namespace) -> TrainingRun:
    """Load the data and the encoder, and collect the held-out texts before training starts."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and args.trainer != "topk":
        raise SystemExit("--resume is only supported by the topk trainer.")

    device = resolve_device(args.device)
    columns = [TextColumn.parse(spec) for spec in args.columns]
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
        model=args.model,
        columns=columns,
        max_seq_length=args.max_seq_length,
        layer=args.layer,
        include_prompt=args.include_prompt,
    )
    print(f"muscari {__version__}: encoder on {device}, d_in={source.d_in}", file=sys.stderr, flush=True)

    run = TrainingRun(args, out, device, columns, rows, source, provenance=_provenance(args, columns))
    eval_tokens = default_eval_tokens(args.num_latents) if args.eval_tokens is None else args.eval_tokens
    if args.holdout_pct > 0 and eval_tokens > 0:
        run.eval_texts = source.collect_texts(run.texts("holdout"), eval_tokens)

    source.reset_counters()
    return run
