"""Which tokens a head pools: the content of a text, without its frame and without its prompt.

Both heads select tokens here, so that an SAE head and a vocabulary head built for the same
encoder pool exactly the same positions.
"""

from __future__ import annotations

from typing import Any

import torch

from .prompt_boundary import PromptBoundary


class ContentTokens:
    """Mixin for a pooling module with ``special_token_ids`` and ``include_prompt`` attributes.

    ``special_token_ids`` are the ids left out of the pooling; ``None`` means they are taken from
    the model's tokenizer when the model is assembled. Unless ``include_prompt`` is set, the tokens
    of the prompt are left out as well.

    Sentence Transformers passes the number of tokens the prompt has on its own as
    ``prompt_length``. In front of a text the prompt can have one token fewer: a tokenizer that
    writes a space into the next word (``"query: "`` + ``"Tokyo"`` gives ``"▁Tokyo"``) leaves a
    last token that carries text. A text that starts with a prompt of the model up to its last
    token, followed by a token that begins with that last token, is therefore pooled from one
    position earlier (``PromptBoundary``). This is what an SAE trained with the same prompt and a
    fast tokenizer saw (``EncoderActivationSource`` keeps a token that ends after the prompt).
    Any other text, one with a prompt the model does not list among them, is cut at
    ``prompt_length``.

    In a model with two encoders the head reads the tokenizer of its own route.
    """

    special_token_ids: list[int] | None
    include_prompt: bool

    # What the head knows of the model it is part of; not saved with the head.
    _boundary: PromptBoundary | None = None

    def on_model_ready(self, model: Any) -> None:
        """Take the special tokens from the tokenizer in front of the head unless they were given, and note the model."""
        boundary = PromptBoundary(model, self)
        tokenizer = boundary.tokenizer
        if self.special_token_ids is None and tokenizer is not None:
            framing = (getattr(tokenizer, f"{name}_token_id", None) for name in ("cls", "sep", "bos", "eos", "pad"))
            self.special_token_ids = sorted({int(token_id) for token_id in framing if token_id is not None})

        self._boundary = boundary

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
            length = int(prompt_length)
            end = length if self._boundary is None else self._boundary.end(input_ids, flat, batch_size, length)
            keep = keep & (positions >= end)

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
