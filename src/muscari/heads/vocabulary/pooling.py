"""``VocabularyPooling``: shifted, fanned-out SPLADE pooling of the content tokens' logits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..content import ContentTokens
from ..persistence import SavedHead, drop_agreeing
from ..sae.pooling import SATURATIONS
from .forward import VocabularyForward
from .removed import drop_removed_settings


class VocabularyPooling(ContentTokens, VocabularyForward, SavedHead):
    """Shifted, fanned-out SPLADE pooling of masked-language-model logits over content tokens.

    Args:
        embedding_dimension: width of the logits, the dimension of the output (named as in
            ``SpladePooling``; ``vocabulary_size`` in muscari 0.1).
        shift: ``theta``, subtracted from every logit before ReLU.
        fan_out: logits kept per token after the shift; ``None`` keeps all of them.
        include_prompt: pool the prompt's tokens too; by default they are left out when the
            model passes a prompt length.
        special_token_ids: ids that are never pooled; filled in from the tokenizer's framing
            tokens when the module becomes part of a model. ``[]`` pools every attended token.
        masked_tokens: vocabulary entries that never get a weight: ``-1e4`` is put in place of
            their shifted logits before the fan-out, so they take no slot of it either. The
            Shizuku vocabulary models do this during training for punctuation, symbols, byte
            fallbacks and special tokens (``noise_token_ids`` finds such entries) and write the
            same value into the head's bias afterwards (``muscari.heads.suppress_tokens``).
        fold: merge vocabulary entries after the pooling. ``fold_index`` then holds, for every
            entry, the entry that stands for its group; that entry receives the largest weight
            of the group and the others become zero. SPARSEUP merges entries that differ in
            case or in the word-boundary marker this way, in training and at inference
            (``case_space_fold`` builds that index). The index is saved with the module.
        saturation: ``"log1p"`` applies ``log(1 + x)`` after the ReLU, as SPLADE does; ``"none"``
            pools the ReLU as it is. The same setting as in ``SAEPooling``; a saved head of muscari
            0.1 with ``saturate`` loads with it.

    The input ``token_embeddings`` are the logits ``(batch, length, embedding_dimension)`` of a
    ``Transformer`` with ``transformer_task="fill-mask"``. The pooling runs in float32.
    """

    config_keys: list[str] = [
        "embedding_dimension",
        "shift",
        "fan_out",
        "include_prompt",
        "special_token_ids",
        "masked_tokens",
        "fold",
        "saturation",
    ]
    config_key_renames = {"vocabulary_size": "embedding_dimension"}
    fold_index: torch.Tensor | None

    def __init__(
        self,
        embedding_dimension: int,
        shift: float = 0.0,
        fan_out: int | None = None,
        include_prompt: bool = False,
        special_token_ids: Sequence[int] | None = None,
        masked_tokens: Sequence[int] | None = None,
        fold: bool = False,
        saturation: str = "log1p",
    ) -> None:
        super().__init__()
        if fan_out is not None and not 0 < fan_out <= embedding_dimension:
            raise ValueError("fan_out must be between 1 and embedding_dimension, or None.")
        if saturation not in SATURATIONS:
            raise ValueError(f"saturation must be one of {SATURATIONS}, got {saturation!r}.")

        self.embedding_dimension = embedding_dimension
        self.include_prompt = include_prompt
        self.special_token_ids = None if special_token_ids is None else sorted(int(i) for i in special_token_ids)
        self.masked_tokens = sorted({int(i) for i in masked_tokens or []})
        if self.masked_tokens and not 0 <= self.masked_tokens[0] <= self.masked_tokens[-1] < embedding_dimension:
            raise ValueError("masked_tokens must be vocabulary entries.")

        self.shift = float(shift)
        self.fan_out = fan_out
        self.saturation = saturation

        self.fold = fold
        self.register_buffer("fold_index", torch.arange(embedding_dimension) if fold else None)

    def set_fold(self, index: torch.Tensor | Sequence[int]) -> None:
        """Use ``index`` ``(embedding_dimension,)`` as the entry that stands for each entry.

        Raises:
            ValueError: if the module was built without ``fold``, or the index has the wrong
                size, points outside the vocabulary, or names an entry that stands for another.
        """
        index = torch.as_tensor(index, dtype=torch.long)

        if self.fold_index is None:
            raise ValueError("Build the module with fold=True to merge entries.")
        if index.shape != (self.embedding_dimension,) or index.min() < 0 or index.max() >= self.embedding_dimension:
            raise ValueError("The fold index needs one vocabulary entry per vocabulary entry.")
        if not torch.equal(index[index], index):
            raise ValueError("An entry that stands for a group must stand for itself.")

        self.fold_index.copy_(index.to(self.fold_index.device))

    def get_embedding_dimension(self) -> int:
        return self.embedding_dimension

    @classmethod
    def load_config(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The saved settings: ``saturate`` (a flag in muscari 0.1) read as ``saturation``, without the removed ones.

        Raises:
            ValueError: if a config holds ``saturate`` and ``saturation`` and they disagree, or if the head
                used a setting that muscari 1.2 removed.
        """
        config = drop_removed_settings(super().load_config(*args, **kwargs))
        if "saturate" not in config:
            return config
        if "saturation" not in config:
            config["saturation"] = "log1p" if config.pop("saturate") else "none"
        else:
            drop_agreeing(config, "saturate", "saturation", "log1p" if config["saturate"] else "none")
        return config

    def stores_weights(self) -> bool:
        """The fold index is a tensor; without it the config is enough."""
        return self.fold
