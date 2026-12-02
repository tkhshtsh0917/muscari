"""Reconstruction quality and dictionary use of an exported SAE on a set of activations."""

from __future__ import annotations

import torch

from .exported import ExportedSAE

# A latent that fires on more than this share of tokens is reported as "dense".
DENSE_FREQUENCY = 0.1

# A latent that fires less often than this fraction of the average latent is reported as
# "rarely used". The average firing frequency of a latent is ``l0 / num_latents``.
RARE_RELATIVE_FREQUENCY = 0.1


def _frequency_summary(fire_counts: torch.Tensor, n_tokens: int, num_latents: int) -> dict[str, float]:
    frequencies = fire_counts.float() / n_tokens
    l0 = fire_counts.sum().item() / n_tokens
    rare_below = RARE_RELATIVE_FREQUENCY * l0 / num_latents

    return {
        "l0": l0,
        "never_fired_frac": (fire_counts == 0).float().mean().item(),
        "rare_frac": (frequencies < rare_below).float().mean().item(),
        "dense_frac": (frequencies > DENSE_FREQUENCY).float().mean().item(),
        "median_frequency": frequencies.median().item(),
        "max_frequency": frequencies.max().item(),
    }


@torch.no_grad()
def evaluate_sae(
    sae: ExportedSAE,
    activations: torch.Tensor,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Measure reconstruction and how evenly the dictionary is used on ``activations`` ``(n, d_in)``.

    Returns:
        ``fvu``: squared reconstruction error over the variance around the mean activation.
        ``l0``: mean number of active latents per token.
        ``never_fired_frac``: share of latents that never fire on these tokens.
        ``rare_frac``: share of latents that fire less than a tenth as often as the average
        latent (the average frequency is ``l0 / num_latents``); never-fired latents included.
        ``dense_frac``: share of latents that fire on more than 10% of the tokens.
        ``median_frequency``: the firing frequency of the median latent.
        ``max_frequency``: the largest share of tokens any single latent fires on.
        ``eval_tokens``: number of activations evaluated.

    The frequency figures depend on ``eval_tokens``: with few tokens many rare latents have had
    no chance to fire, so compare ``never_fired_frac`` only between equally sized samples.

    Raises:
        ValueError: if ``activations`` is empty or has the wrong width.
    """
    if activations.ndim != 2 or activations.shape[0] == 0 or activations.shape[1] != sae.d_in:
        raise ValueError(f"activations must be a non-empty (n, {sae.d_in}) tensor.")

    device = sae.encoder_weight.device
    n_tokens = activations.shape[0]
    mean = activations.mean(dim=0, keepdim=True).to(device)

    residual = 0.0
    total = 0.0
    fire_counts = torch.zeros(sae.num_latents, dtype=torch.long, device=device)

    for start in range(0, n_tokens, batch_size):
        x = activations[start : start + batch_size].to(device)
        features = sae.encode(x)

        residual += (x - sae.reconstruct(x, features)).pow(2).sum().item()
        total += (x - mean).pow(2).sum().item()
        fire_counts += (features > 0).sum(dim=0)

    return {
        "fvu": residual / max(total, 1e-12),
        **_frequency_summary(fire_counts, n_tokens, sae.num_latents),
        "eval_tokens": n_tokens,
    }
