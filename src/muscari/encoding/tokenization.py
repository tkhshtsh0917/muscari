"""Tokenize prompted texts and mark the positions that carry the text itself."""

from __future__ import annotations

from typing import Any

import torch


class ContentTokenizer:
    """Mixin that tokenizes ``prompt + text`` and finds the content tokens.

    Content tokens are the attended positions that are neither special tokens nor, unless
    ``include_prompt`` is set, tokens that lie entirely inside the prompt. The class using it
    provides ``tokenizer``, ``max_seq_length``, ``include_prompt`` and ``prompts``.
    """

    tokenizer: Any
    max_seq_length: int
    include_prompt: bool
    prompts: dict[str, str]
    _prompt_token_counts: dict[str, int]

    def tokenize(self, kinds: list[str], texts: list[str]) -> tuple[Any, torch.Tensor]:
        """Tokenize one batch as ``encode_texts`` does and return the encoding and the content mask.

        Each kind is the name of a prompt in ``prompts`` or the prompt itself. The mask is
        boolean ``(batch, seq)`` and marks the positions whose activations ``encode_texts``
        returns.

        Raises:
            ValueError: if ``kinds`` and ``texts`` differ in length.
        """
        return self._tokenize([self.prompts.get(kind, kind) for kind in kinds], texts)

    def _tokenize(self, prompts: list[str], texts: list[str]) -> tuple[Any, torch.Tensor]:
        encoding = self.tokenizer(
            [prompt + text for prompt, text in zip(prompts, texts, strict=True)],
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_special_tokens_mask=True,
            return_offsets_mapping=bool(getattr(self.tokenizer, "is_fast", False)),
            return_tensors="pt",
        )
        return encoding, self._content_mask(encoding, prompts)

    def _content_mask(self, encoding: Any, prompts: list[str]) -> torch.Tensor:
        """Boolean ``(batch, seq)`` mask of the positions whose activations are kept."""
        mask = encoding["attention_mask"].bool() & ~encoding["special_tokens_mask"].bool()
        if self.include_prompt or not any(prompts):
            return mask

        if "offset_mapping" in encoding:
            # A token belongs to the prompt when its character span ends inside the prompt. A
            # token that straddles the boundary carries text, so it is kept.
            prompt_chars = torch.tensor([len(prompt) for prompt in prompts]).unsqueeze(1)
            return mask & (encoding["offset_mapping"][..., 1] > prompt_chars)

        # Slow tokenizers report no offsets: drop the first n content tokens of each row, where
        # n is the number of tokens the prompt yields when tokenized on its own.
        for row, prompt in enumerate(prompts):
            content_positions = mask[row].nonzero().squeeze(-1)
            mask[row, content_positions[: self._prompt_tokens(prompt)]] = False

        return mask

    def _prompt_tokens(self, prompt: str) -> int:
        """Number of tokens ``prompt`` yields on its own, without special tokens; cached."""
        if prompt not in self._prompt_token_counts:
            ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            self._prompt_token_counts[prompt] = len(ids)

        return self._prompt_token_counts[prompt]
