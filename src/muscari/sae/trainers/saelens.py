"""Train with SAELens' ``SAETrainer`` on the same encoder activations.

SAELens' stock runner loads decoder LLMs through TransformerLens. ``SAETrainer`` itself only
needs an iterator of ``(batch, d_in)`` activation tensors, which is what
``muscari.encoding`` produces, so the encoder never has to be wrapped as a hooked model.

Differences from ``TopKTrainer`` that are fixed inside SAELens (checked against 6.56):

* the auxiliary loss uses ``d_in // 2`` dead latents instead of a configurable ``aux_k`` and
  is not variance-normalised, so ``aux_loss_coefficient`` lives on a different scale;
* dead latents are counted in training steps (``dead_feature_window``), not tokens;
* ``batchtopk`` keeps the top ``k * batch`` activations across the whole batch and is exported
  as a JumpReLU SAE with one threshold per latent, so the number of active latents varies from
  token to token.

One thing is changed on purpose: the decoder bias starts at the geometric median of the first
batch instead of zero. Encoder hidden states can have a large common component; with a zero
bias the top-k selection then locks onto the few latents aligned with it. Pass
``init_b_dec=False`` for SAELens' own initialisation.

Requires the ``saelens`` extra: ``pip install "muscari[saelens]"``.
"""

from __future__ import annotations

import itertools
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from ...devices import resolve_device
from ..conversion import save_saelens_sae
from ..metrics import geometric_median
from .saelens_config import SAELensTrainerConfig
from .saelens_setup import new_training_sae, trainer_config

# Latents that did not fire over this many of the last training tokens are reported as unused.
UNUSED_WINDOW_TOKENS = 10_000_000


def _on_device(batches: Iterable[torch.Tensor], device: torch.device) -> Iterator[torch.Tensor]:
    for batch in batches:
        yield batch.to(device)


def _start_at_median(sae: Any, batches: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Set ``b_dec`` to the geometric median of the first batch and return the whole stream."""
    stream = iter(batches)
    first = next(stream)

    with torch.no_grad():
        sae.b_dec.copy_(geometric_median(first[:32_768]).to(sae.b_dec))

    return itertools.chain([first], stream)


def _unused_frac(trainer: Any, cfg: SAELensTrainerConfig) -> tuple[float, int]:
    """Share of unused latents over the same token window the topk trainer reports, and that window.

    SAELens counts forward passes since a latent last fired; they are converted to tokens.
    """
    window_tokens = min(UNUSED_WINDOW_TOKENS, cfg.total_steps * cfg.batch_tokens)
    window_steps = max(1, window_tokens // cfg.batch_tokens)
    unused = (trainer.n_forward_passes_since_fired >= window_steps).float().mean().item()

    return unused, window_tokens


def train_with_saelens(
    cfg: SAELensTrainerConfig,
    d_in: int,
    batches: Iterable[torch.Tensor],
    out_dir: str | Path,
    export_config: dict[str, Any] | None = None,
) -> Path:
    """Run ``SAETrainer.fit()`` and write the result in muscari's common format.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    Args:
        cfg: hyperparameters.
        d_in: width of the activations.
        batches: activation batches ``(batch_tokens, d_in)``; must provide at least
            ``cfg.total_steps`` of them.
        out_dir: where ``sae.safetensors`` and ``sae_config.json`` are written.
        export_config: extra provenance stored in ``sae_config.json``.

    Returns:
        The output directory.

    Raises:
        ImportError: if SAELens is not installed.
    """
    device = resolve_device(cfg.device)
    sae = new_training_sae(cfg, d_in, device)  # raises the ImportError first

    from sae_lens.training.sae_trainer import SAETrainer

    stream = _start_at_median(sae, batches) if cfg.init_b_dec else iter(batches)

    trainer = SAETrainer(
        cfg=trainer_config(cfg, device),
        sae=sae,
        data_provider=_on_device(stream, device),
    )
    trained = trainer.fit()
    unused_frac, window_tokens = _unused_frac(trainer, cfg)

    with tempfile.TemporaryDirectory() as temporary:
        trained.save_inference_model(temporary)
        return save_saelens_sae(
            out_dir,
            temporary,
            config={
                **(export_config or {}),
                "trainer": f"saelens-{cfg.architecture}",
                "b_dec_init": "geometric_median" if cfg.init_b_dec else "zero",
                "train_unused_frac": unused_frac,
                "train_unused_window_tokens": window_tokens,
            },
        )
