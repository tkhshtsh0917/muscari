"""Hyperparameters of the SAELens backend."""

from __future__ import annotations

from dataclasses import dataclass

ARCHITECTURES = ("topk", "batchtopk")


@dataclass
class SAELensTrainerConfig:
    """Hyperparameters passed on to SAELens.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    Attributes:
        architecture: ``"topk"`` or ``"batchtopk"``.
        num_latents: dictionary size (``d_sae`` in SAELens).
        k: active latents per token (on average for ``batchtopk``).
        aux_loss_coefficient: SAELens' weight of its auxiliary loss. Not comparable to
            ``TopKTrainerConfig.aux_coef``.
        dead_after_tokens: converted to SAELens' ``dead_feature_window`` in steps.
        lr: peak learning rate.
        lr_end: learning rate at the end of the cosine schedule.
        warmup_frac: share of the steps spent on linear warmup.
        adam_betas: Adam ``(beta1, beta2)``.
        total_tokens: training length in tokens.
        batch_tokens: activations per optimisation step.
        amp: let SAELens run under autocast.
        init_b_dec: start the decoder bias at the geometric median of the first batch, as the
            ``topk`` trainer does. SAELens itself starts it at zero.
        seed: seed for the SAE initialisation.
        log_to_wandb: send SAELens' metrics to Weights & Biases.
        wandb_project: project name used when logging is on.
        device: ``"auto"`` or a device string.
    """

    architecture: str = "topk"
    num_latents: int = 65_536
    k: int = 16
    aux_loss_coefficient: float = 1.0
    dead_after_tokens: int = 10_000_000
    lr: float = 5e-4
    lr_end: float = 5e-6
    warmup_frac: float = 0.05
    adam_betas: tuple[float, float] = (0.9, 0.999)
    total_tokens: int = 1_000_000_000
    batch_tokens: int = 8192
    amp: bool = False
    init_b_dec: bool = True
    seed: int = 42
    log_to_wandb: bool = False
    wandb_project: str = "muscari"
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}, got {self.architecture!r}.")
        if self.num_latents < 1 or self.k < 1 or self.k > self.num_latents:
            raise ValueError("Need 1 <= k <= num_latents.")
        if self.batch_tokens < 1 or self.total_tokens < self.batch_tokens:
            raise ValueError("Need batch_tokens >= 1 and total_tokens >= batch_tokens.")
        if self.lr <= 0 or not 0 <= self.warmup_frac < 1:
            raise ValueError("Need lr > 0 and 0 <= warmup_frac < 1.")

    @property
    def total_steps(self) -> int:
        return self.total_tokens // self.batch_tokens
