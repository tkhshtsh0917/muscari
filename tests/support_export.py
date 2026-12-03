"""Shared pieces of the export tests."""

from __future__ import annotations

import torch

from muscari import load_sae
from muscari.sae import save_sae


def signed_identity_sae(tmp_path, d_in: int = 4, **overrides):
    """An SAE that reconstructs exactly: latents i and d+i carry ReLU(x_i) and ReLU(-x_i)."""
    identity = torch.eye(d_in)
    arguments = {
        "encoder_weight": torch.cat([identity, -identity]),
        "encoder_bias": torch.zeros(2 * d_in),
        "decoder_weight": torch.cat([identity, -identity], dim=1),
        "decoder_bias": torch.zeros(d_in),
        "config": {"k": d_in},
    }
    arguments.update(overrides)
    return load_sae(save_sae(tmp_path, **arguments))
