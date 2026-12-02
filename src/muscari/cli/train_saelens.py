"""The ``saelens`` trainer path of ``train-sae``."""

from __future__ import annotations

from ..encoding import shuffled_batches
from ..sae.trainers import SAELensTrainerConfig, train_with_saelens
from .training_run import TrainingRun


def train_saelens(run: TrainingRun) -> None:
    """Train with SAELens and export with the run's provenance; SAELens reports no step times."""
    args = run.args
    config = SAELensTrainerConfig(
        architecture=args.architecture,
        num_latents=args.num_latents,
        k=args.k,
        aux_loss_coefficient=args.aux_loss_coefficient,
        dead_after_tokens=args.dead_after_tokens,
        lr=args.lr,
        lr_end=args.lr / 100,
        warmup_frac=args.warmup_frac,
        total_tokens=args.total_tokens,
        batch_tokens=args.batch_tokens,
        amp=args.amp,
        init_b_dec=not args.zero_b_dec,
        seed=args.seed,
        log_to_wandb=args.wandb,
        device=str(run.device),
    )

    batches = shuffled_batches(
        run.source.stream(run.training_texts()),
        batch_tokens=args.batch_tokens,
        buffer_tokens=args.buffer_tokens,
        seed=args.seed,
    )
    train_with_saelens(
        config,
        run.source.d_in,
        run.prepared(batches),
        run.out,
        export_config={**run.provenance, "tokens_trained": config.total_steps * args.batch_tokens},
    )
