"""Which tokens a head pools: the content of a text, without its frame and without its prompt.

Both heads select tokens here, so that an SAE head and a vocabulary head built for the same
encoder pool exactly the same positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


class ContentTokens:
    """Mixin for a pooling module with ``special_token_ids`` and ``include_prompt`` attributes.

    ``special_token_ids`` are the ids left out of the pooling; ``None`` means they are taken from
    the model's tokenizer when the model is assembled. Unless ``include_prompt`` is set, the tokens
    of the prompt are left out as well.

    Sentence Transformers passes the number of tokens the prompt has on its own as
    ``prompt_length``. In front of a text the prompt can have one token fewer: a tokenizer that
    writes a space into the next word (``"query: "`` + ``"Tokyo"`` gives ``"▁Tokyo"``) leaves a
    last token that carries text. For the prompts of the model, the head therefore counts how many
    leading tokens of each text are those of the prompt alone, and pools from there. This is what
    an SAE trained with the same prompt saw (``EncoderActivationSource`` keeps a token that ends
    after the prompt). A prompt the model does not list is cut at ``prompt_length``.
    """

    special_token_ids: list[int] | None
    include_prompt: bool

    # The tokenizer and the prompts of the model the head is part of; not saved with the head.
    _tokenizer: Any = None
    _prompts: Mapping[str, str] | None = None
    _prompt_ids: dict[str, list[int]] | None = None

    def on_model_ready(self, model: Any) -> None:
        """Take the special tokens from the model's tokenizer unless they were given, and note its prompts."""
        tokenizer = getattr(model, "tokenizer", None)
        if self.special_token_ids is None and tokenizer is not None:
            framing = (getattr(tokenizer, f"{name}_token_id", None) for name in ("cls", "sep", "bos", "eos", "pad"))
            self.special_token_ids = sorted({int(token_id) for token_id in framing if token_id is not None})

        self._tokenizer = tokenizer
        self._prompts = getattr(model, "prompts", None)
        self._prompt_ids = {}

    def _prompts_of_length(self, length: int) -> list[list[int]]:
        """Token ids of each prompt of the model that has ``length`` tokens on its own, counted as ST counts."""
        if self._tokenizer is None or not self._prompts or self._prompt_ids is None:
            return []

        closing = set(getattr(self._tokenizer, "all_special_ids", []))
        for prompt in self._prompts.values():
            if prompt and prompt not in self._prompt_ids:
                ids = [int(token_id) for token_id in self._tokenizer(prompt)["input_ids"]]
                self._prompt_ids[prompt] = ids[:-1] if ids and ids[-1] in closing else ids

        current = {prompt for prompt in self._prompts.values() if prompt}
        return [ids for prompt, ids in self._prompt_ids.items() if prompt in current and len(ids) == length]

    def _prompt_end(self, input_ids: torch.Tensor, flat: tuple[torch.Tensor, ...], batch_size: int, length: int) -> Any:
        """The first position after the prompt: ``length``, or one less for the texts whose first word took its end.

        ``flat`` holds, for every position, the row of its text, its place in the text and whether it is attended.
        """
        prompts = self._prompts_of_length(length)
        if not prompts:
            return length

        rows, positions, attended = flat
        leading = attended & (positions >= 0) & (positions < length)
        first = input_ids.new_full((batch_size, length), -1)
        first[rows[leading], positions[leading]] = input_ids[leading]

        matched = [(first == first.new_tensor(prompt)).long().cumprod(dim=1).sum(dim=1) for prompt in prompts]
        shared = torch.stack(matched).amax(dim=0)
        # Fewer shared tokens than that means another prompt was used; then Sentence Transformers' count stands.
        end = torch.where(shared >= length - 1, shared, torch.full_like(shared, length))

        return end[rows]

    def _content_tokens(self, features: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return the states of the content tokens, the row of the text each belongs to, and the batch size."""
        if self.special_token_ids is None:
            raise RuntimeError(
                "The head does not know the special tokens. Build the model with the head among its "
                "modules, call on_model_ready(model), or pass special_token_ids."
            )

        states, rows, positions, keep, batch_size = _flat_tokens(features)
        device = states.device

        special = torch.tensor(self.special_token_ids, dtype=torch.long, device=device)
        input_ids = features["input_ids"].to(device).reshape(-1)
        attended = keep
        keep = keep & ~(input_ids.unsqueeze(1) == special).any(dim=1)

        prompt_length = None if self.include_prompt else features.get("prompt_length")
        if prompt_length is not None:
            # An int at inference; during training a tensor holding the same value for every row.
            if isinstance(prompt_length, torch.Tensor):
                prompt_length = int(prompt_length.reshape(-1)[0].item())
            flat = (rows, positions, attended)
            keep = keep & (positions >= self._prompt_end(input_ids, flat, batch_size, int(prompt_length)))

        return states[keep], rows[keep], batch_size


def _flat_tokens(features: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Every position as one row: states, text row, position in its text, attended, batch size."""
    states = features["token_embeddings"]
    device = states.device

    if "cu_seq_lens_q" in features:
        # Sentence Transformers packed the batch into one sequence without padding.
        states = states.reshape(-1, states.shape[-1])
        bounds = features["cu_seq_lens_q"].to(device)
        lengths = bounds[1:] - bounds[:-1]
        batch_size = int(lengths.shape[0])
        rows = torch.repeat_interleave(torch.arange(batch_size, device=device), lengths)
        positions = torch.arange(states.shape[0], device=device) - bounds[:-1][rows]
        keep = torch.ones(states.shape[0], dtype=torch.bool, device=device)
        return states, rows, positions, keep, batch_size

    batch_size, length, width = states.shape
    attention = features["attention_mask"].to(device).long()
    # Counted from the first attended token, so that left padding is handled as well.
    positions = (attention.cumsum(dim=1) - 1).reshape(-1)
    rows = torch.arange(batch_size, device=device).repeat_interleave(length)
    keep = attention.reshape(-1) > 0

    return states.reshape(-1, width), rows, positions, keep, batch_size
