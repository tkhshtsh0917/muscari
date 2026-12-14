"""``VocabularyPooling``: shifted, fanned-out SPLADE pooling of the content tokens' logits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..capacity import TermCapacity
from ..content import ContentTokens
from ..persistence import SavedHead, drop_agreeing
from ..sae.pooling import SATURATIONS
from .forward import VocabularyForward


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
        probability_threshold: normalise the logits of every token to log-probabilities and
            keep the entries whose probability exceeds this value, instead of shifting the
            logits (``muscari.heads.scores``). ``shift`` must then be 0.
        temperature: divides the logits before that normalisation.
        energy: share of the token's log-sum-exp that is added back to the normalised scores.
        energy_center: subtracted from the log-sum-exp first.
        saturation: ``"log1p"`` applies ``log(1 + x)`` after the ReLU, as SPLADE does; ``"none"``
            pools the ReLU as it is, for normalised scores, which are log-ratios already. The same
            setting as in ``SAEPooling``; a saved head of muscari 0.1 with ``saturate`` loads with it.
        capacity: largest share of the texts an entry should appear in. In training the head
            then keeps one bias per entry that holds the entry at this limit
            (``muscari.heads.capacity``); the biases are saved with the module.
        capacity_rate: how fast those biases move.
        capacity_window: number of texts the running shares remember.

    The input ``token_embeddings`` are the logits ``(batch, length, embedding_dimension)`` of a
    ``Transformer`` with ``transformer_task="fill-mask"``. The pooling runs in float32.

    Experimental arguments: ``probability_threshold``, ``temperature``, ``energy``, ``energy_center``, ``capacity``, ``capacity_rate``,
    ``capacity_window`` are outside the interface promised to stay stable from 1.0
    and may change in a minor release; a saved config that holds them still loads in every 1.x release.
    """

    config_keys: list[str] = [
        "embedding_dimension",
        "shift",
        "fan_out",
        "include_prompt",
        "special_token_ids",
        "masked_tokens",
        "fold",
        "probability_threshold",
        "temperature",
        "energy",
        "energy_center",
        "saturation",
        "capacity",
        "capacity_rate",
        "capacity_window",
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
        probability_threshold: float | None = None,
        temperature: float = 1.0,
        energy: float = 0.0,
        energy_center: float = 0.0,
        saturation: str = "log1p",
        capacity: float | None = None,
        capacity_rate: float = 0.25,
        capacity_window: int = 2000,
    ) -> None:
        super().__init__()
        _check_settings(embedding_dimension, shift, fan_out, probability_threshold, temperature)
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
        self.probability_threshold = probability_threshold
        self.temperature = float(temperature)
        self.energy = float(energy)
        self.energy_center = float(energy_center)
        self.saturation = saturation

        self.fold = fold
        self.register_buffer("fold_index", torch.arange(embedding_dimension) if fold else None)

        self.capacity = capacity
        self.capacity_rate = float(capacity_rate)
        self.capacity_window = int(capacity_window)
        self.term_capacity = (
            None if capacity is None else TermCapacity(embedding_dimension, capacity, capacity_rate, capacity_window)
        )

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
        """The saved settings, with ``saturate`` (a flag in muscari 0.1) read as ``saturation``.

        Raises:
            ValueError: if a config holds both and they disagree.
        """
        config = super().load_config(*args, **kwargs)
        if "saturate" not in config:
            return config
        if "saturation" not in config:
            config["saturation"] = "log1p" if config.pop("saturate") else "none"
        else:
            drop_agreeing(config, "saturate", "saturation", "log1p" if config["saturate"] else "none")
        return config

    def stores_weights(self) -> bool:
        """The fold index and the capacity biases are tensors; without them the config is enough."""
        return self.fold or self.term_capacity is not None


def _check_settings(
    embedding_dimension: int,
    shift: float,
    fan_out: int | None,
    probability_threshold: float | None,
    temperature: float,
) -> None:
    if fan_out is not None and not 0 < fan_out <= embedding_dimension:
        raise ValueError("fan_out must be between 1 and embedding_dimension, or None.")
    if probability_threshold is not None and not 0 < probability_threshold < 1:
        raise ValueError("probability_threshold must be between 0 and 1, or None.")
    if probability_threshold is not None and shift:
        raise ValueError("Use either a shift or a probability_threshold, not both.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
