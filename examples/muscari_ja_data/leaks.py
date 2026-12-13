"""Which training rows touch an evaluation set: the check behind the step ``pairs``."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .texts import contains_anchor, normalise


class Leaks:
    """Decides whether a training row touches an evaluation set, and counts the rows it drops by set and reason.

    A row touches a set when its question, normalised, is one of the set's queries, or when its
    positive contains a piece of one of the set's documents. The queries and pieces are those of
    ``keys.json`` from the step ``sets``.
    """

    def __init__(self, keys_file: Path) -> None:
        """Read the queries and pieces of ``keys.json``, by the set they come from."""
        keys = json.loads(keys_file.read_text(encoding="utf-8"))
        self.queries = {query: name for name, found in keys.items() for query in found["queries"]}
        self.documents = {name: set(found["documents"]) for name, found in keys.items()}
        self.every_piece = set().union(*self.documents.values())
        self.dropped: Counter[str] = Counter()

    def touches(self, question: str, positive: str) -> bool:
        """Whether the row must be dropped; counts it under the first set it touches."""
        by_query = self.queries.get(normalise(question))
        if by_query:
            self.dropped[f"{by_query}: question"] += 1
            return True

        if not contains_anchor(positive, self.every_piece):
            return False

        owner = next(name for name, pieces in self.documents.items() if contains_anchor(positive, pieces))
        self.dropped[f"{owner}: positive"] += 1
        return True
