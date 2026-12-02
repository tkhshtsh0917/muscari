"""Hyperparameters of ``TopKTrainer``.

The defaults are the ones stated on the model card of ``mahiyama/modernbert-ja-310m-sae``, the
SAE behind the Japanese SAE-SPLADE models "Shizuku": 65,536 latents, ``k = 16``, AuxK with 256
latents and coefficient 1/32, Adam at 5e-4, 5% linear warmup followed by cosine decay, and
batches of 8,192 tokens.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TopKTrainerConfig:
    """Hyperparameters of ``TopKTrainer``.

    Attributes:
        num_latents: dictionary size ``M``.
        k: active latents per token.
        aux_k: dead latents used by the auxiliary reconstruction; 0 disables AuxK.
        aux_coef: weight of the auxiliary loss.
        dead_after_tokens: a latent is dead once it has not fired for this many tokens.
        lr: peak learning rate of Adam.
        warmup_frac: share of the steps spent on linear warmup.
        adam_betas: Adam ``(beta1, beta2)``.
        adam_eps: Adam epsilon.
        total_tokens: training length in tokens; the number of steps is this over
            ``batch_tokens``.
        batch_tokens: activations per optimisation step.
        amp: run the SAE forward pass under bfloat16 autocast. Only used on CUDA.
        log_every: steps between log records.
        checkpoint_every: steps between checkpoints, with one more at the end; 0 writes none.
        seed: seed for the SAE initialisation.
        device: ``"auto"`` or a device string.
    """

    num_latents: int = 65_536
    k: int = 16
    aux_k: int = 256
    aux_coef: float = 1 / 32
    dead_after_tokens: int = 10_000_000
    lr: float = 5e-4
    warmup_frac: float = 0.05
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    total_tokens: int = 1_000_000_000
    batch_tokens: int = 8192
    amp: bool = False
    log_every: int = 100
    checkpoint_every: int = 0
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.num_latents < 1 or self.k < 1 or self.k > self.num_latents:
            raise ValueError("Need 1 <= k <= num_latents.")
        if self.aux_k < 0 or self.aux_coef < 0:
            raise ValueError("aux_k and aux_coef must not be negative.")
        if self.batch_tokens < 1 or self.total_tokens < self.batch_tokens:
            raise ValueError("Need batch_tokens >= 1 and total_tokens >= batch_tokens.")
        if self.lr <= 0 or not 0 <= self.warmup_frac < 1:
            raise ValueError("Need lr > 0 and 0 <= warmup_frac < 1.")
        if self.dead_after_tokens < 1 or self.log_every < 1 or self.checkpoint_every < 0:
            raise ValueError("Need dead_after_tokens >= 1, log_every >= 1 and checkpoint_every >= 0.")

    @property
    def total_steps(self) -> int:
        return self.total_tokens // self.batch_tokens

    @property
    def warmup_steps(self) -> int:
        return int(self.warmup_frac * self.total_steps)
