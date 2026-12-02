"""Which dataset columns to read, with the prompt the encoder expects for each."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class TextColumn:
    """A dataset column, the prompt the encoder expects for its texts, and what kind of text it holds.

    Statistics are reported per kind of text, for example separately for queries and
    documents. The prompt usually tells the kinds apart. An encoder that takes no prompt needs
    a ``label`` instead, and so do two kinds that share a prompt.
    """

    name: str
    prompt: str = ""
    label: str | None = None

    @property
    def kind(self) -> str:
        """The name the texts of this column are grouped under: the label, or else the prompt."""
        return self.prompt if self.label is None else self.label

    @classmethod
    def parse(cls, spec: str) -> TextColumn:
        """Parse ``name``, ``name=prompt``, ``name:label`` or ``name:label=prompt``.

        Everything after the first ``=`` is the prompt, verbatim, so a trailing space such as
        the one in ``"query: "`` is kept. A column whose name contains ``:`` cannot be given
        this way; construct the ``TextColumn`` directly.

        Raises:
            ValueError: if the column name or a label announced by ``:`` is empty.
        """
        head, separator, prompt = spec.partition("=")
        name, colon, label = head.partition(":")

        if not name:
            raise ValueError(f"Column spec {spec!r} has no column name.")
        if colon and not label:
            raise ValueError(f"Column spec {spec!r} has an empty label.")

        return cls(name=name, prompt=prompt if separator else "", label=label if colon else None)


def prompt_of_kind(columns: Iterable[TextColumn]) -> dict[str, str]:
    """Map each kind of text to the prompt its columns prepend.

    Raises:
        ValueError: if two columns of the same kind prepend different prompts.
    """
    prompts: dict[str, str] = {}

    for column in columns:
        if prompts.setdefault(column.kind, column.prompt) != column.prompt:
            raise ValueError(f"Columns labelled {column.kind!r} use different prompts; give them different labels.")

    return prompts
