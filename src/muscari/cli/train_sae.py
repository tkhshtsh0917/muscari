"""``muscari train-sae``: stream texts through a frozen encoder, train an SAE, export and evaluate it.

The texts go through the encoder on the fly, the token activations are shuffled in a buffer and
one of the two trainers trains on them. The SAE is exported in the common format and evaluated
on held-out texts; ``metrics.json`` holds the result.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from ..sae import load_sae
from .sae_metrics import evaluate_by_kind
from .train_sae_parser import build_parser
from .training_run import TrainingRun, start_run

__all__ = ["build_parser", "run"]


def _metrics(run: TrainingRun, started: float, sae_seconds: float | None) -> dict[str, Any]:
    exported = load_sae(run.out, run.device)
    source = run.source
    metrics: dict[str, Any] = {
        "texts_encoded": source.texts_seen,
        "tokens_encoded": source.tokens_seen,
        "tokens_encoded_by_kind": dict(source.tokens_by_kind),
        "epochs_started": run.epochs_started,
        "train_unused_frac": exported.config.get("train_unused_frac"),
        "train_unused_window_tokens": exported.config.get("train_unused_window_tokens"),
        "wall_seconds": time.perf_counter() - started,
        "encoder_seconds": source.encode_seconds,
        "sae_seconds": sae_seconds,
    }
    if run.eval_texts is not None:
        metrics.update(evaluate_by_kind(exported, run.eval_texts))

    return metrics


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``train-sae`` and return the final metrics."""
    started = time.perf_counter()
    training = start_run(args)

    if args.trainer == "topk":
        from .train_topk import train_topk

        sae_seconds: float | None = train_topk(training)
    else:
        from .train_saelens import train_saelens

        train_saelens(training)
        sae_seconds = None

    metrics = _metrics(training, started, sae_seconds)
    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    (training.out / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return metrics
