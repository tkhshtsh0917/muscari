"""Use an exported SAE as the head of a Sentence Transformers sparse encoder.

A SPLADE model scores every vocabulary entry at every token with its language-model head,
saturates the scores and takes the maximum over the tokens. ``SAEPooling`` does the same with
the SAE's latents in place of the vocabulary: the encoder's final hidden states go through the
SAE's encoder, the active latents are saturated with ``log1p`` and pooled with a maximum over
the content tokens. The output has one dimension per latent and feeds the losses, trainer and
evaluators of ``sentence_transformers.sparse_encoder`` unchanged.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ...sae import ExportedSAE, load_sae
from ..content import ContentTokens
from ..persistence import SavedHead
from .forward import SAEForward

ACTIVATIONS = ("topk", "jumprelu")
SATURATIONS = ("log1p", "none")


class SAEPooling(ContentTokens, SAEForward, SavedHead):
    """Turn token states into one sparse vector per text with the encoder half of an SAE.

    For every content token ``h``: ``pre = h @ encoder_weight.T + encoder_bias``; a Top-K SAE
    keeps the ``k`` largest entries, a JumpReLU SAE those above their threshold; the kept
    entries pass through ReLU and, unless ``saturation="none"``, ``log1p``. A text's vector
    holds, for each latent, the maximum over its content tokens. Padding, special tokens and,
    by default, the tokens of the prompt are not content, which matches what the SAE was
    trained on.

    Args:
        d_in: width of the token states.
        num_latents: number of latents, the dimension of the output.
        k: latents kept per token; required for ``activation="topk"``. It need not be the ``k``
            the SAE was trained with: SAE-SPLADE (Zong et al., arXiv 2604.21511) treats the two
            as separate settings and reports that this per-token limit shapes sparsity more than
            the FLOPS regulariser does.
        saturation: ``"log1p"`` applies ``log(1 + x)`` to the kept activations, as SPLADE,
            SAE-SPLADE, SPLARE and the Shizuku models do; ``"none"`` keeps them as they are, as
            LightOn's SlideOn does, whose scores are raw dot products. The scale of the scores,
            and with it the scale a contrastive loss needs, differs between the two.
        activation: ``"topk"`` or ``"jumprelu"``.
        normalize_states: scale every token state to unit length before the SAE's encoder. It
            must match how the SAE was trained; ``from_sae`` takes it from the SAE's config.
        include_prompt: pool the prompt's tokens too. By default they are left out when the
            model passes a prompt length. A last token of the prompt that takes in the start of
            the text is content for the prompts the model lists, as it was when the SAE was
            trained (see ``ContentTokens``).
        special_token_ids: ids that are never pooled. Filled in when the module becomes part of
            a model, with the tokens the tokenizer adds around a text: classifier, separator,
            beginning, end and padding. Unknown and mask tokens can occur inside a text and were
            content when the SAE was trained, so they are pooled.
        masked_latents: latents whose output is always zero, for example ones that are active
            in nearly every text and so cannot tell texts apart.
        latent_gate: multiply each latent's pooled weight by a trained non-negative factor that
            starts at one, as SlideOn's head does. The factor is trained even when ``trainable``
            is off; a latent whose factor reaches zero is switched off.
        trainable: train the SAE's encoder together with the transformer. The default keeps it
            frozen, as the Shizuku models and SPLARE do; SlideOn trains it.
        chunk_size: content tokens processed at a time; bounds the size of the
            ``(tokens, num_latents)`` product. Named after the same setting of ``SpladePooling``;
            a saved head of muscari 0.1 with ``token_chunk`` loads with it.

    The decoder of the SAE is not needed for retrieval and is not stored.

    While ``balance_terms`` is a list, every training forward appends one load-balance term to
    it, as in SlideOn: ``num_latents * sum_j usage_j * probability_j``, where ``usage_j`` is the
    share of the kept entries that fall on latent ``j`` (a constant) and ``probability_j`` is
    the mean over the tokens of the softmax of ``pre``. It is 1 when either is uniform and
    grows when few latents take most tokens; its gradient lowers the pre-activations of the
    latents in use relative to the others. ``muscari.training.losses.LoadBalancedSpladeLoss`` collects
    these terms. The softmax needs the gradient of all ``num_latents`` pre-activations of every
    token, which is recomputed chunk by chunk in the backward pass instead of being stored.

    Raises:
        ValueError: if ``activation`` or ``saturation`` is not one of the names above, if ``k``
            is missing or outside 1 to ``num_latents`` for a Top-K head, if ``chunk_size`` is
            not positive, or if ``masked_latents`` holds an index outside the SAE.
    """

    config_keys: list[str] = [
        "d_in",
        "num_latents",
        "k",
        "activation",
        "saturation",
        "normalize_states",
        "include_prompt",
        "special_token_ids",
        "masked_latents",
        "latent_gate",
        "trainable",
        "chunk_size",
    ]
    config_key_renames = {"token_chunk": "chunk_size"}

    def __init__(
        self,
        d_in: int,
        num_latents: int,
        k: int | None = None,
        activation: str = "topk",
        saturation: str = "log1p",
        normalize_states: bool = False,
        include_prompt: bool = False,
        special_token_ids: Sequence[int] | None = None,
        masked_latents: Sequence[int] | None = None,
        latent_gate: bool = False,
        trainable: bool = False,
        chunk_size: int = 4096,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}.")
        if saturation not in SATURATIONS:
            raise ValueError(f"saturation must be one of {SATURATIONS}, got {saturation!r}.")
        if activation == "topk" and (k is None or not 0 < k <= num_latents):
            raise ValueError("A Top-K head needs k between 1 and num_latents.")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")

        self.d_in = d_in
        self.num_latents = num_latents
        self.k = k
        self.activation = activation
        self.saturation = saturation
        self.normalize_states = normalize_states
        self.include_prompt = include_prompt
        self.special_token_ids = None if special_token_ids is None else sorted(int(i) for i in special_token_ids)
        self.masked_latents = sorted({int(i) for i in masked_latents or []})
        if self.masked_latents and not 0 <= self.masked_latents[0] <= self.masked_latents[-1] < num_latents:
            raise ValueError("masked_latents must be latents of the SAE, from 0 to num_latents - 1.")
        self.latent_gate = latent_gate
        self.trainable = trainable
        self.chunk_size = chunk_size
        self.balance_terms: list[torch.Tensor] | None = None

        self.encoder_weight = nn.Parameter(torch.zeros(num_latents, d_in), requires_grad=trainable)
        self.encoder_bias = nn.Parameter(torch.zeros(num_latents), requires_grad=trainable)
        self.threshold: torch.Tensor | None
        self.register_buffer("threshold", torch.zeros(num_latents) if activation == "jumprelu" else None)
        self.gate = nn.Parameter(torch.ones(num_latents)) if latent_gate else None

    @classmethod
    def from_sae(cls, sae: ExportedSAE | str | Path, **kwargs: Any) -> SAEPooling:
        """Build the head from an exported SAE or the directory that holds one.

        ``kwargs`` are the constructor arguments other than the sizes and the activation rule.
        For a Top-K SAE, ``k`` overrides the number of latents kept per token, which otherwise
        is the SAE's own.

        Raises:
            ValueError: if ``k`` is given for a JumpReLU SAE, whose threshold decides what is kept.
        """
        if not isinstance(sae, ExportedSAE):
            sae = load_sae(sae)

        jumprelu = sae.threshold is not None
        k = kwargs.pop("k", None)
        if jumprelu and k is not None:
            raise ValueError("k cannot be set for a JumpReLU SAE.")

        head = cls(
            d_in=sae.d_in,
            num_latents=sae.num_latents,
            k=None if jumprelu else int(sae.config["k"] if k is None else k),
            normalize_states=kwargs.pop("normalize_states", sae.normalize_inputs),
            activation="jumprelu" if jumprelu else "topk",
            **kwargs,
        )

        with torch.no_grad():
            head.encoder_weight.copy_(sae.encoder_weight)
            head.encoder_bias.copy_(sae.encoder_bias)
            if head.threshold is not None and sae.threshold is not None:
                head.threshold.copy_(sae.threshold)

        return head

    def get_embedding_dimension(self) -> int:
        return self.num_latents
