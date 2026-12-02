"""Translate ``SAELensTrainerConfig`` into SAELens' own SAE and trainer configurations.

Requires the ``saelens`` extra: ``pip install "muscari[saelens]"``.
"""

from __future__ import annotations

from typing import Any

import torch

from .saelens_config import SAELensTrainerConfig

_MISSING = 'The SAELens backend needs the extra: pip install "muscari[saelens]"'


def new_training_sae(cfg: SAELensTrainerConfig, d_in: int, device: torch.device) -> Any:
    """A freshly initialised SAELens ``TrainingSAE`` of the configured architecture.

    Raises:
        ImportError: if SAELens is not installed.
    """
    try:
        from sae_lens import BatchTopKTrainingSAEConfig, TopKTrainingSAEConfig
        from sae_lens.saes.sae import TrainingSAE
    except ImportError as error:
        raise ImportError(_MISSING) from error

    config_classes = {"topk": TopKTrainingSAEConfig, "batchtopk": BatchTopKTrainingSAEConfig}
    sae_config = config_classes[cfg.architecture](
        d_in=d_in,
        d_sae=cfg.num_latents,
        k=cfg.k,
        aux_loss_coefficient=cfg.aux_loss_coefficient,
        normalize_activations="none",
        device=str(device),
    )

    torch.manual_seed(cfg.seed)
    return TrainingSAE.from_dict(sae_config.to_dict())


def trainer_config(cfg: SAELensTrainerConfig, device: torch.device) -> Any:
    """SAELens' ``SAETrainerConfig``: cosine schedule, no checkpoints, dead window in steps."""
    from sae_lens.config import LoggingConfig, SAETrainerConfig

    return SAETrainerConfig(
        total_training_samples=cfg.total_steps * cfg.batch_tokens,
        train_batch_size_samples=cfg.batch_tokens,
        device=str(device),
        lr=cfg.lr,
        lr_end=cfg.lr_end,
        lr_scheduler_name="cosineannealing",
        lr_warm_up_steps=int(cfg.warmup_frac * cfg.total_steps),
        adam_beta1=cfg.adam_betas[0],
        adam_beta2=cfg.adam_betas[1],
        autocast=cfg.amp,
        dead_feature_window=max(1, cfg.dead_after_tokens // cfg.batch_tokens),
        feature_sampling_window=max(1, min(2000, cfg.total_steps)),
        n_checkpoints=0,
        checkpoint_path=None,
        save_final_checkpoint=False,
        logger=LoggingConfig(
            log_to_wandb=cfg.log_to_wandb,
            wandb_project=cfg.wandb_project,
        ),
    )
