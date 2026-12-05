"""The prompts a builder registers on a ``SparseEncoder``: those given with a text."""

from __future__ import annotations

from collections.abc import Mapping


def registered_prompts(prompts: Mapping[str, str | None] | None) -> dict[str, str] | None:
    """``prompts`` without the names given no text, or ``None`` when none is left.

    The names are those of ``SparseEncoder.prompts``: ``encode_query`` uses ``"query"`` and
    ``encode_document`` uses ``"document"``.
    """
    kept = {name: prompt for name, prompt in (prompts or {}).items() if prompt}
    return kept or None
