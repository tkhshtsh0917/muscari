"""Where a prompt ends in front of a text, for the heads that leave the prompt out of the pooling.

Sentence Transformers passes the number of tokens the prompt has on its own. In front of a text
the prompt can have one token fewer: a tokenizer that writes a space into the next word
(``"query: "`` + ``"Tokyo"`` gives ``"▁Tokyo"``) leaves a last token that carries text.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any

import torch


def own_tokenizer(model: Any, head: Any) -> Any:
    """The tokenizer of the modules in front of ``head``: that of its route in a Router, else the model's."""
    for module in getattr(model, "children", list)():
        for modules in getattr(module, "sub_modules", {}).values():
            if any(member is head for member in modules):
                return getattr(modules[0], "tokenizer", None)

    return getattr(model, "tokenizer", None)


class PromptBoundary:
    """The prompts of a model and what its tokenizer makes of them.

    The prompts are read from the model at every call, so that prompts set after the model was
    built count. A copy of the head (``copy.deepcopy``, pickling) loses the model and keeps the
    prompts as they were then; ``on_model_ready`` of the head renews it.
    """

    def __init__(self, model: Any, head: Any) -> None:
        self.tokenizer = own_tokenizer(model, head)
        self._model: weakref.ref[Any] | None = weakref.ref(model)
        self._prompts: dict[str, str] = {}
        self._pieces: list[str] | None = None
        self._known: dict[str, tuple[list[int], torch.Tensor]] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_model": None, "_prompts": dict(self.prompts())}

    def prompts(self) -> Mapping[str, str]:
        """The prompts of the model now, or those at the time of the copy if the model is gone."""
        model = self._model() if self._model is not None else None
        if model is None:
            return self._prompts

        return getattr(model, "prompts", None) or {}

    def _tokens(self, prompt: str) -> tuple[list[int], torch.Tensor]:
        """The ids of the prompt alone, as Sentence Transformers counts them, and the ids that begin with its last."""
        if prompt not in self._known:
            closing = set(getattr(self.tokenizer, "all_special_ids", []))
            ids = [int(token_id) for token_id in self.tokenizer(prompt)["input_ids"]]
            ids = ids[:-1] if ids and ids[-1] in closing else ids

            if self._pieces is None:
                self._pieces = [
                    str(piece) for piece in self.tokenizer.convert_ids_to_tokens(range(len(self.tokenizer)))
                ]
            last = self._pieces[ids[-1]] if ids and ids[-1] < len(self._pieces) else None
            # A token that begins with the prompt's last one and goes on is that token joined to the text.
            joins = [last is not None and piece != last and piece.startswith(last) for piece in self._pieces]
            self._known[prompt] = (ids, torch.tensor(joins, dtype=torch.bool))

        return self._known[prompt]

    def end(
        self,
        input_ids: torch.Tensor,
        flat: tuple[torch.Tensor, ...],
        batch_size: int,
        length: int,
    ) -> int | torch.Tensor:
        """The first position after the prompt: ``length``, or one less for the texts whose first word took its end.

        ``flat`` holds, for every position, the row of its text, its place in the text and whether it
        is attended. A text is cut one token earlier only if its first tokens are those of a prompt
        of the model up to the last, and the token in the last one's place begins with it. Anything
        else, a prompt the model does not list among them, is cut at ``length``.
        """
        current = {prompt for prompt in self.prompts().values() if prompt} if self.tokenizer is not None else set()
        known = [tokens for tokens in map(self._tokens, sorted(current)) if len(tokens[0]) == length]
        if not known:
            return length

        rows, positions, attended = flat
        leading = attended & (positions >= 0) & (positions < length)
        first = input_ids.new_full((batch_size, length), -1)
        first[rows[leading], positions[leading]] = input_ids[leading]
        last = first[:, length - 1]
        end = torch.full_like(last, length)

        for ids, joins in known:
            shared = (first == first.new_tensor(ids)).long().cumprod(dim=1).sum(dim=1)
            joined = joins.to(first.device)[last.clamp(min=0, max=joins.numel() - 1)] & (last >= 0)
            end = torch.where((shared == length - 1) & joined, end - 1, end)

        return end.clamp(min=length - 1)[rows]
