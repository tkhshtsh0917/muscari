"""Per-token scores of vocabulary entries, before the ReLU of a vocabulary head.

A masked-language-model head defines its logits only up to one constant per token: the softmax
cross-entropy it was trained with does not change when the same number is added to every logit
of a token. A logit therefore splits into two parts,

    L_ij = log p_ij + E_i,        E_i = logsumexp_j L_ij,

the log-probability of entry ``j`` at token ``i`` and the token's own constant. SPLADE and the
logit shift of SPARSEUP threshold the sum with one constant for all tokens. ``token_scores`` can
threshold the log-probability instead and add back a chosen share of ``E_i``:

    s_ij = log p_ij - log(threshold) + energy * (E_i - center)

With ``energy=0`` an entry is kept when its probability exceeds ``threshold``, so a token keeps
fewer than ``1 / threshold`` entries and no score exceeds ``-log(threshold)``. With ``energy=1``
and temperature 1 the score is the logit shifted by ``center + log(threshold)``.

The normalised form is this project's own and is experimental. The design guide reports the
small runs made with it: on a 30M encoder it gave more accurate small vectors than the shift,
on a 310M encoder it stayed below the shifted head and the SAE head.
"""

from __future__ import annotations

import math

import torch


def token_energy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """``E_i`` of every token: the log-sum-exp of its logits divided by ``temperature``.

    Experimental: outside the interface promised to stay stable from 1.0; it may change in a minor release.
    """
    return torch.logsumexp(logits / temperature, dim=-1)


def token_scores(
    logits: torch.Tensor,
    *,
    shift: float = 0.0,
    probability_threshold: float | None = None,
    temperature: float = 1.0,
    energy: float = 0.0,
    energy_center: float = 0.0,
) -> torch.Tensor:
    """Scores ``(tokens, vocabulary)`` whose positive part a vocabulary head pools.

    Without ``probability_threshold`` this is the shifted logit, ``logits - shift``. With it,
    the logits are divided by ``temperature`` and normalised per token as the module describes.

    Experimental arguments: ``probability_threshold``, ``temperature``, ``energy``, ``energy_center`` are outside the interface promised to stay stable from 1.0
    and may change in a minor release; a saved config that holds them still loads in every 1.x release.
    """
    if probability_threshold is None:
        return logits - shift

    scaled = logits / temperature
    energies = torch.logsumexp(scaled, dim=-1, keepdim=True)
    scores = scaled - energies - math.log(probability_threshold)

    if energy:
        scores = scores + energy * (energies - energy_center)
    return scores
