"""Which tokens a head pools: the content of a text, without its frame and without its prompt.

Both heads select tokens here, so that an SAE head and a vocabulary head built for the same
encoder pool exactly the same positions.
"""

from __future__ import annotations

from typing import Any

import torch


class ContentTokens:
    """Mixin for a pooling module with ``special_token_ids`` and ``include_prompt`` attributes.

    ``special_token_ids`` are the ids left out of the pooling; ``None`` means they are taken from
    the model's tokenizer when the model is assembled. Unless ``include_prompt`` is set, the tokens
    of the prompt, whose length Sentence Transformers passes as ``prompt_length``, are left out as well.
    """

    special_token_ids: list[int] | None
    include_prompt: bool

    def on_model_ready(self, model: Any) -> None:
        """Take the ids of the tokens that frame a text from the model's tokenizer unless they were given."""
        tokenizer = getattr(model, "tokenizer", None)
        if self.special_token_ids is None and tokenizer is not None:
            framing = (getattr(tokenizer, f"{name}_token_id", None) for name in ("cls", "sep", "bos", "eos", "pad"))
            self.special_token_ids = sorted({int(token_id) for token_id in framing if token_id is not None})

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
        keep = keep & ~(input_ids.unsqueeze(1) == special).any(dim=1)

        prompt_length = None if self.include_prompt else features.get("prompt_length")
        if prompt_length is not None:
            # An int at inference; during training a tensor holding the same value for every row.
            if isinstance(prompt_length, torch.Tensor):
                prompt_length = int(prompt_length.reshape(-1)[0].item())
            keep = keep & (positions >= int(prompt_length))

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
