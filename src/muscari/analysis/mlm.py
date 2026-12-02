"""Masked-language-model loss recovered: how much of an encoder's own task survives the SAE.

For an encoder that still has its language-model head, the final hidden states can be replaced
before the head reads them. Replacing them with the SAE's reconstruction costs some loss;
replacing them with one constant vector costs nearly all the head can lose. Where the SAE falls
between the untouched encoder and that constant is the loss recovered.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..encoding import EncoderActivationSource
from ..sae import ExportedSAE
from .masking import masked_batches, masked_loss


def load_masked_lm(model_name_or_path: str, *, revision: str | None = None) -> Any:
    """Load an encoder together with its language-model head.

    Raises:
        ValueError: if the checkpoint holds no trained head, as with encoders saved after
            fine-tuning as embedding models. A head initialised at random would yield a loss
            that means nothing.
    """
    from transformers import AutoModelForMaskedLM

    model, info = AutoModelForMaskedLM.from_pretrained(model_name_or_path, revision=revision, output_loading_info=True)

    # The output projection is usually tied to the input embeddings and then absent from the file.
    missing = sorted(key for key in info["missing_keys"] if not key.endswith(("decoder.weight", "decoder.bias")))
    if missing:
        raise ValueError(f"{model_name_or_path} has no trained language-model head (missing weights: {missing[:3]}).")

    return model


class _MeanState:
    """Running mean of the observed states, summed on the CPU in float64 (Apple MPS has no float64)."""

    def __init__(self, d_in: int) -> None:
        self.total = torch.zeros(d_in, dtype=torch.float64)
        self.count = 0

    def __call__(self, states: torch.Tensor) -> None:
        self.total.add_(states.sum(dim=0).cpu().double())
        self.count += states.shape[0]

    def mean(self) -> torch.Tensor:
        return (self.total / self.count).float()


@torch.no_grad()
def mlm_loss_recovered(
    sae: ExportedSAE,
    model: Any,
    source: EncoderActivationSource,
    texts: Sequence[tuple[str, str]],
    *,
    mask_probability: float = 0.15,
    batch_size: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Compare the masked-language-model loss with and without the SAE in the path.

    Each content token is replaced by the mask token with probability ``mask_probability``.
    The loss is the mean cross-entropy over the masked positions, measured three times on the
    same masked inputs: with the encoder untouched (``loss_clean``), with the final hidden
    state of every content position replaced by the SAE's reconstruction (``loss_spliced``),
    and with it replaced by the mean of those states over all evaluated texts
    (``loss_mean``). Special and prompt positions are never replaced.

    Args:
        sae: an exported SAE trained on ``last_hidden_state`` of this encoder.
        model: the encoder with its head, from ``load_masked_lm``. It is moved to the device of
            ``source``.
        source: supplies the tokenizer, the prompts, the truncation length and the content
            mask. Its own model is not used.
        texts: ``(kind, text)`` pairs, as for the other methods of ``source``.
        mask_probability: share of content tokens masked.
        batch_size: texts per forward pass. The head produces one logit per vocabulary entry
            and position, so keep this small.
        seed: seed of the mask.

    Returns:
        ``loss_clean``, ``loss_spliced``, ``loss_mean``, ``recovered``
        ``= (loss_mean - loss_spliced) / (loss_mean - loss_clean)``, ``masked_tokens`` and
        ``texts``.

    Raises:
        ValueError: if the tokenizer has no mask token, ``texts`` is empty or nothing was masked.
    """
    if getattr(source.tokenizer, "mask_token_id", None) is None:
        raise ValueError("The tokenizer has no mask token.")
    if not texts:
        raise ValueError("texts is empty.")
    if not 0 < mask_probability < 1:
        raise ValueError("mask_probability must be between 0 and 1.")

    batches = masked_batches(source, texts, mask_probability=mask_probability, batch_size=batch_size, seed=seed)
    if not batches:
        raise ValueError("No token was masked; give more or longer texts.")

    device = source.device
    model = model.to(device).eval()
    sae = sae.to(device)
    mean_state = _MeanState(sae.d_in)
    masked_tokens = sum(int(batch.masked.sum()) for batch in batches)

    clean = masked_loss(model, batches, device, observe=mean_state) / masked_tokens
    spliced = masked_loss(model, batches, device, replace=sae.forward) / masked_tokens
    mean = mean_state.mean().to(device)
    ablated = masked_loss(model, batches, device, replace=lambda states: mean.expand_as(states)) / masked_tokens

    return {
        "loss_clean": clean,
        "loss_spliced": spliced,
        "loss_mean": ablated,
        "recovered": (ablated - spliced) / (ablated - clean),
        "masked_tokens": masked_tokens,
        "texts": len(texts),
    }
