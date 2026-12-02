"""An SAE head for a second, smaller encoder: start it from a linear map between the two encoders.

An SAE is trained on the token states of one encoder. To encode queries with a smaller encoder
and still land in the same latents (``muscari.heads.routes``), the query side needs its own
head from its own hidden size to those latents. This module starts that head from a ridge
regression: with the same tokenizer the two encoders see the same tokens, so the states of the
small one can be regressed onto the states of the large one, token by token,

    h_large ~ h_small @ W + c,

and the SAE's encoder is composed with that map:

    pre = h_large @ E.T + b  ~  h_small @ (E @ W.T).T + (b + E @ c).

The head is then trained with the retriever. Starting it this way is this project's own choice;
no published method is followed and its effect has not been measured.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from ...encoding import EncoderActivationSource
from ...sae import ExportedSAE
from .pooling import SAEPooling


class _Moments:
    """Running sums for a ridge regression of ``y`` on ``x``, in float64 on the CPU."""

    def __init__(self, d_x: int, d_y: int) -> None:
        self.n = 0
        self.sum_x = torch.zeros(d_x, dtype=torch.float64)
        self.sum_y = torch.zeros(d_y, dtype=torch.float64)
        self.xx = torch.zeros(d_x, d_x, dtype=torch.float64)
        self.xy = torch.zeros(d_x, d_y, dtype=torch.float64)

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x, y = x.cpu().double(), y.cpu().double()

        self.n += x.shape[0]
        self.sum_x += x.sum(dim=0)
        self.sum_y += y.sum(dim=0)
        self.xx += x.T @ x
        self.xy += x.T @ y

    def solve(self, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
        """``(W, c)`` minimising ``|y - x @ W - c|^2 + ridge * mean variance of x * |W|^2``."""
        mean_x, mean_y = self.sum_x / self.n, self.sum_y / self.n
        covariance = self.xx / self.n - torch.outer(mean_x, mean_x)
        cross = self.xy / self.n - torch.outer(mean_x, mean_y)

        penalty = ridge * covariance.diagonal().mean() * torch.eye(covariance.shape[0], dtype=torch.float64)
        weight = torch.linalg.solve(covariance + penalty, cross)
        return weight.float(), (mean_y - mean_x @ weight).float()


@torch.no_grad()
def fit_state_map(
    small: EncoderActivationSource,
    large: EncoderActivationSource,
    texts: Sequence[tuple[str, str]],
    *,
    ridge: float = 1e-3,
    unit_length: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regress the content-token states of ``large`` on those of ``small`` over ``texts``.

    Args:
        small: source of the encoder whose states are mapped.
        large: source of the encoder whose states are the target, with the same tokenizer and prompts.
        texts: ``(kind, text)`` pairs, as for the other methods of a source.
        ridge: strength of the penalty, relative to the mean variance of the small states.
        unit_length: scale the states of ``large`` to unit length first, for an SAE that was
            trained on unit-length activations.

    Returns:
        ``W`` ``(d_small, d_large)`` and ``c`` ``(d_large,)`` with ``h_large ~ h_small @ W + c``.

    Raises:
        ValueError: if the two encoders split a text into different tokens, or no token is found.
    """
    moments = _Moments(small.d_in, large.d_in)

    for start in range(0, len(texts), small.text_batch_size):
        chunk = texts[start : start + small.text_batch_size]
        kinds, batch_texts = [kind for kind, _ in chunk], [text for _, text in chunk]
        x, y = small.encode_texts(kinds, batch_texts), large.encode_texts(kinds, batch_texts)

        if not torch.equal(x.token_ids, y.token_ids):
            raise ValueError("The two encoders tokenize the texts differently; they need the same tokenizer.")

        states = F.normalize(y.activations, dim=-1) if unit_length else y.activations
        moments.add(x.activations, states)

    if moments.n == 0:
        raise ValueError("The texts have no content tokens.")

    return moments.solve(ridge)


@torch.no_grad()
def stitched_query_head(
    sae: ExportedSAE,
    weight: torch.Tensor,
    offset: torch.Tensor,
    *,
    k: int | None = None,
    **kwargs: object,
) -> SAEPooling:
    """A trainable ``SAEPooling`` for the small encoder, started from the SAE composed with the map.

    ``weight`` and ``offset`` come from ``fit_state_map``. ``k`` defaults to the SAE's own;
    ``kwargs`` are further arguments of ``SAEPooling``. The head takes states as they are, since
    the map already targets the scale the SAE was trained on.
    """
    jumprelu = sae.threshold is not None
    head = SAEPooling(
        d_in=weight.shape[0],
        num_latents=sae.num_latents,
        k=None if jumprelu else int(sae.config["k"] if k is None else k),
        activation="jumprelu" if jumprelu else "topk",
        normalize_states=False,
        trainable=True,
        **kwargs,  # type: ignore[arg-type]
    )

    encoder = sae.encoder_weight.cpu().float()
    head.encoder_weight.copy_(encoder @ weight.T)
    head.encoder_bias.copy_(sae.encoder_bias.cpu().float() + encoder @ offset)
    if head.threshold is not None and sae.threshold is not None:
        head.threshold.copy_(sae.threshold)

    return head
