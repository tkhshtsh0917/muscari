"""One on-disk format for SAEs from either trainer.

``sae.safetensors`` holds

    encoder.weight  (num_latents, d_in)
    encoder.bias    (num_latents,)   with the b_dec subtraction folded in: b_enc - W_enc @ b_dec
    decoder.weight  (d_in, num_latents)
    decoder.bias    (d_in,)          = b_dec
    threshold       (num_latents,)   only for JumpReLU-style SAEs (SAELens BatchTopK)

so encoding needs no decoder tensor: ``pre = x @ encoder.weight.T + encoder.bias``.
``sae_config.json`` records the sizes, the activation rule and how the SAE was made.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

WEIGHTS_NAME = "sae.safetensors"
CONFIG_NAME = "sae_config.json"
# A reader refuses files of a newer version instead of misreading them.
FORMAT_VERSION = 1


def _check_shapes(
    encoder_weight: torch.Tensor,
    encoder_bias: torch.Tensor,
    decoder_weight: torch.Tensor,
    decoder_bias: torch.Tensor,
) -> None:
    num_latents, d_in = encoder_weight.shape

    if decoder_weight.shape != (d_in, num_latents):
        raise ValueError(f"decoder.weight must be {(d_in, num_latents)}, got {tuple(decoder_weight.shape)}.")
    if encoder_bias.shape != (num_latents,) or decoder_bias.shape != (d_in,):
        raise ValueError("encoder.bias must be (num_latents,) and decoder.bias must be (d_in,).")


def save_sae(
    out_dir: str | Path,
    *,
    encoder_weight: torch.Tensor,
    encoder_bias: torch.Tensor,
    decoder_weight: torch.Tensor,
    decoder_bias: torch.Tensor,
    config: dict[str, Any],
    threshold: torch.Tensor | None = None,
) -> Path:
    """Write the tensors and config in the common format and return the directory.

    ``config`` must contain ``k`` unless ``threshold`` is given. ``d_in``, ``num_latents``,
    ``activation`` and ``format_version`` are derived here and override any such keys.
    ``normalize_inputs: true`` records that the SAE was trained on activations scaled to unit
    length; ``ExportedSAE`` and the retrieval head then scale their inputs the same way.

    Raises:
        ValueError: if the tensor shapes disagree or a Top-K SAE has no ``k``.
    """
    _check_shapes(encoder_weight, encoder_bias, decoder_weight, decoder_bias)
    if threshold is None and "k" not in config:
        raise ValueError("A Top-K SAE needs 'k' in its config.")

    tensors = {
        "encoder.weight": encoder_weight,
        "encoder.bias": encoder_bias,
        "decoder.weight": decoder_weight,
        "decoder.bias": decoder_bias,
    }
    if threshold is not None:
        tensors["threshold"] = threshold

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.detach().float().cpu().contiguous() for name, tensor in tensors.items()},
        out / WEIGHTS_NAME,
    )

    num_latents, d_in = encoder_weight.shape
    full_config = {
        **config,
        "format_version": FORMAT_VERSION,
        "d_in": d_in,
        "num_latents": num_latents,
        "activation": "jumprelu" if threshold is not None else "topk",
    }
    (out / CONFIG_NAME).write_text(
        json.dumps(full_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def read_config(sae_dir: str | Path) -> dict[str, Any]:
    """The parsed ``sae_config.json`` of a saved SAE.

    Raises:
        FileNotFoundError: if there is no config.
        ValueError: if it was written by a newer format version.
    """
    source = Path(sae_dir)
    config: dict[str, Any] = json.loads((source / CONFIG_NAME).read_text(encoding="utf-8"))

    if int(config.get("format_version", FORMAT_VERSION)) > FORMAT_VERSION:
        raise ValueError(f"{source} uses format version {config['format_version']}; upgrade muscari to read it.")

    return config
