"""The ``topk`` trainer path of ``train-sae``, with checkpoints and resumption."""

from __future__ import annotations

import itertools
import sys
from collections.abc import Iterator

from ..encoding import shuffled_batches
from ..sae import save_topk_sae
from ..sae.trainers import CHECKPOINT_NAME, TopKTrainer, TopKTrainerConfig
from .options import print_json
from .training_run import TrainingRun


def _config(run: TrainingRun) -> TopKTrainerConfig:
    args = run.args
    return TopKTrainerConfig(
        num_latents=args.num_latents,
        k=args.k,
        aux_k=args.aux_k,
        aux_coef=args.aux_coef,
        dead_after_tokens=args.dead_after_tokens,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        adam_eps=args.adam_eps,
        total_tokens=args.total_tokens,
        batch_tokens=args.batch_tokens,
        amp=args.amp,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
        device=str(run.device),
    )


def _resume(run: TrainingRun, trainer: TopKTrainer) -> int:
    """Restore the checkpoint in the output directory and return the number of texts to skip."""
    if not (run.out / CHECKPOINT_NAME).is_file():
        raise SystemExit(f"--resume needs {CHECKPOINT_NAME} in the output directory; none was found.")

    data_state = trainer.load_checkpoint(run.out / CHECKPOINT_NAME)
    if bool(data_state.get("normalize_inputs", 0)) != run.args.normalize_inputs:
        raise SystemExit("--normalize-inputs does not match the checkpoint; resume with the original setting.")

    skipped = int(data_state.get("texts_seen", 0))
    print(f"resumed at step {trainer.step}; skipping {skipped} texts already encoded", file=sys.stderr, flush=True)
    return skipped


def train_topk(run: TrainingRun) -> float:
    """Train, export with the run's provenance, and return the seconds spent in SAE steps."""
    args, source = run.args, run.source
    trainer = TopKTrainer(_config(run), source.d_in)

    texts: Iterator[tuple[str, str]] = run.training_texts()
    skipped = _resume(run, trainer) if args.resume else 0
    if skipped:
        texts = itertools.islice(texts, skipped, None)

    batches = shuffled_batches(
        source.stream(texts),
        batch_tokens=args.batch_tokens,
        buffer_tokens=args.buffer_tokens,
        seed=args.seed + trainer.step,
    )
    sae = trainer.fit(
        run.prepared(batches),
        out_dir=run.out,
        log_fn=print_json,
        data_state=lambda: {
            "texts_seen": skipped + source.texts_seen,
            "normalize_inputs": int(args.normalize_inputs),
        },
    )

    save_topk_sae(
        run.out,
        sae,
        {
            **run.provenance,
            "trainer": "topk",
            "tokens_trained": trainer.tokens_seen,
            "train_unused_frac": trainer.unused_frac(),
            "train_unused_window_tokens": min(10_000_000, trainer.tokens_seen),
        },
    )
    return trainer.step_seconds
