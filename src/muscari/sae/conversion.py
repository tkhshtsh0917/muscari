"""Write trained SAEs, from either trainer, in the common format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from .format import save_sae
from .model import TopKSAE


def save_topk_sae(out_dir: str | Path, sae: TopKSAE, config: dict[str, Any]) -> Path:
    """Export a ``TopKSAE``, folding ``b_dec`` into the encoder bias."""
    weight = sae.encoder.weight.detach()
    folded_bias = sae.encoder.bias.detach() - weight @ sae.b_dec.detach()

    return save_sae(
        out_dir,
        encoder_weight=weight,
        encoder_bias=folded_bias,
        decoder_weight=sae.decoder.detach().T,
        decoder_bias=sae.b_dec.detach(),
        config={**config, "k": sae.k},
    )


def save_saelens_sae(
    out_dir: str | Path,
    saelens_inference_dir: str | Path,
    config: dict[str, Any],
) -> Path:
    """Convert a directory written by SAELens ``save_inference_model``.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.

    SAELens stores ``W_enc`` as ``(d_in, d_sae)`` and ``W_dec`` as ``(d_sae, d_in)``; its
    inference export has already folded the decoder norms into the weights. A BatchTopK SAE
    arrives as a JumpReLU SAE with a per-latent ``threshold``.

    Raises:
        ValueError: if the SAE was trained with activation normalisation, which cannot be
            folded into this format.
    """
    source = Path(saelens_inference_dir)
    saelens_config = json.loads((source / "cfg.json").read_text(encoding="utf-8"))
    if saelens_config.get("normalize_activations", "none") != "none":
        raise ValueError("normalize_activations must be 'none'; a scaler cannot be folded here.")

    state = load_file(source / "sae_weights.safetensors")
    w_enc, w_dec, b_enc, b_dec = state["W_enc"], state["W_dec"], state["b_enc"], state["b_dec"]
    # SAELens reads a config without this key as True (the default of its SAEConfig), so the same is done here.
    apply_b_dec = saelens_config.get("apply_b_dec_to_input", True)
    folded_bias = b_enc - b_dec @ w_enc if apply_b_dec else b_enc

    extra = {"k": saelens_config["k"]} if "k" in saelens_config else {}
    return save_sae(
        out_dir,
        encoder_weight=w_enc.T,
        encoder_bias=folded_bias,
        decoder_weight=w_dec.T,
        decoder_bias=b_dec,
        threshold=state.get("threshold"),
        config={
            **config,
            **extra,
            "saelens_architecture": saelens_config.get("architecture"),
        },
    )
