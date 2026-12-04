"""Load a saved SAE for inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from ..devices import resolve_device
from .format import CONFIG_NAME, WEIGHTS_NAME, read_config


class ExportedSAE(nn.Module):
    """Inference-only view of a saved SAE; the same code serves both trainers' outputs.

    Attributes:
        config: the parsed ``sae_config.json``.
        encoder_weight: ``(num_latents, d_in)``.
        encoder_bias: ``(num_latents,)`` with ``b_dec`` folded in.
        decoder_weight: ``(d_in, num_latents)``.
        decoder_bias: ``(d_in,)``.
        threshold: ``(num_latents,)`` for JumpReLU SAEs, otherwise ``None``.

    An SAE whose config has ``normalize_inputs`` was trained on activations scaled to unit
    length. ``encode`` then scales its input the same way, so the features do not depend on the
    length of the activation, and ``forward`` gives the reconstruction that length back, so it
    can be compared with, or put in place of, the original activation.
    """

    encoder_weight: torch.Tensor
    encoder_bias: torch.Tensor
    decoder_weight: torch.Tensor
    decoder_bias: torch.Tensor
    threshold: torch.Tensor | None

    def __init__(self, tensors: dict[str, torch.Tensor], config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config

        self.register_buffer("encoder_weight", tensors["encoder.weight"])
        self.register_buffer("encoder_bias", tensors["encoder.bias"])
        self.register_buffer("decoder_weight", tensors["decoder.weight"])
        self.register_buffer("decoder_bias", tensors["decoder.bias"])
        self.register_buffer("threshold", tensors.get("threshold"))

    @property
    def num_latents(self) -> int:
        return int(self.encoder_weight.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.encoder_weight.shape[1])

    @property
    def normalize_inputs(self) -> bool:
        return bool(self.config.get("normalize_inputs", False))

    def encode(self, x: torch.Tensor, k: int | None = None) -> torch.Tensor:
        """Dense, non-negative feature activations ``(..., num_latents)`` for ``x`` ``(..., d_in)``.

        A Top-K SAE keeps the ``k`` largest pre-activations per token after ReLU; ``k``
        defaults to the training value. A JumpReLU SAE keeps every pre-activation above its
        latent's threshold and ignores ``k``.
        """
        if self.normalize_inputs:
            x = F.normalize(x, dim=-1)

        pre = x @ self.encoder_weight.T + self.encoder_bias
        if self.threshold is not None:
            # A threshold below zero would let a negative value through; the head applies the same ReLU.
            return pre.relu() * (pre > self.threshold)

        top_k = int(self.config["k"]) if k is None else k
        values, indices = pre.topk(top_k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values.relu())

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations ``(..., d_in)`` from features ``(..., num_latents)``.

        With ``normalize_inputs`` this is the reconstruction of the unit-length activation;
        ``reconstruct`` restores the length.
        """
        return features @ self.decoder_weight.T + self.decoder_bias

    def reconstruct(self, x: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        """The SAE's reconstruction of ``x`` on the scale of ``x``; ``features`` default to ``encode(x)``."""
        reconstruction = self.decode(self.encode(x) if features is None else features)

        if self.normalize_inputs:
            reconstruction = reconstruction * x.norm(dim=-1, keepdim=True)

        return reconstruction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reconstruct(x)


def resolve_sae_dir(sae: str | Path, *, revision: str | None = None) -> Path:
    """A local directory holding the SAE: ``sae`` itself, or its files fetched from the Hugging Face Hub.

    A path that is not an existing directory is taken as a Hub repository id; only
    ``sae.safetensors`` and ``sae_config.json`` are downloaded.
    """
    if Path(sae).is_dir():
        return Path(sae)

    from huggingface_hub import snapshot_download

    files = [WEIGHTS_NAME, CONFIG_NAME]
    return Path(snapshot_download(str(sae), revision=revision, allow_patterns=files))


def load_sae(
    sae: str | Path,
    device: str | torch.device = "cpu",
    *,
    revision: str | None = None,
) -> ExportedSAE:
    """Load an SAE written by ``save_sae``, from a directory or a Hugging Face Hub repository.

    Raises:
        FileNotFoundError: if the weights or the config are missing.
        ValueError: if the files were written by a newer format version.
    """
    directory = resolve_sae_dir(sae, revision=revision)
    config = read_config(directory)
    tensors = load_file(directory / WEIGHTS_NAME)

    return ExportedSAE(tensors, config).to(resolve_device(device))
