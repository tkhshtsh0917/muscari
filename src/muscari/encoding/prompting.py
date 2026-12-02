"""Encode texts that share one prompt, named or given, as Sentence Transformers does."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .batches import EncodedBatch


class PromptedEncoding:
    """Mixin with ``encode_batch``; the class using it provides ``prompts`` and ``_encode``."""

    prompts: dict[str, str]

    def _encode(self, kinds: list[str], prompts: list[str], texts: list[str]) -> EncodedBatch:
        raise NotImplementedError

    def encode_batch(
        self,
        texts: str | Sequence[str],
        *,
        prompt_name: str | None = None,
        prompt: str | None = None,
    ) -> torch.Tensor:
        """Encode texts that share one prompt and return their content-token activations.

        The prompt follows Sentence Transformers: ``prompt`` is prepended as given,
        ``prompt_name`` names one of ``prompts`` and is ignored when ``prompt`` is set, and with
        neither nothing is prepended. The result is ``(n_content_tokens, d_in)``, rows in the
        order of the texts and of their tokens. The texts are encoded in one forward pass.

        Raises:
            ValueError: if ``prompt_name`` is not a name in ``prompts``.
        """
        texts = [texts] if isinstance(texts, str) else list(texts)
        resolved = self.resolve_prompt(prompt_name=prompt_name, prompt=prompt)
        kind = prompt_name if prompt is None and prompt_name is not None else resolved

        return self._encode([kind] * len(texts), [resolved] * len(texts), texts).activations

    def resolve_prompt(self, *, prompt_name: str | None = None, prompt: str | None = None) -> str:
        """The text ``encode_batch`` prepends for these arguments.

        Raises:
            ValueError: if ``prompt_name`` is not a name in ``prompts``.
        """
        if prompt is not None:
            return prompt
        if prompt_name is None:
            return ""
        if prompt_name not in self.prompts:
            raise ValueError(f"Prompt name {prompt_name!r} is not one of the prompts {sorted(self.prompts)!r}.")

        return self.prompts[prompt_name]
