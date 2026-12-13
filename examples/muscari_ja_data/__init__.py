"""The data of the published muscari-ja models: how their training files and selection sets were made.

Run a step as ``python examples/muscari_ja_data STEP [options]``; ``STEP --help`` describes it.
The steps, in order:

    fetch     the models and datasets at the commits they were read at (revisions.py)
    sets      the test sets, the selection sets dev-jagov and dev-ft7, and keys.json: what
              training must leave out
    pairs     training pairs of three sources (ft7, mqa, jfwir) without the rows that touch a set
    mine      negatives for the mqa and jfwir pairs from a dense retriever
    score     a cross-encoder's scores for every pair (the teacher)
    assemble  mixed.parquet and mixed-filtered.parquet, four negatives a row
    paired    mixed-same-rows-filtered.parquet: the file the published models were trained on

This is a record of how the published models were made, not part of the toolkit's public
interface: its commands, options and outputs may change in any release. The README beside it
gives the commands with the published settings, the time they take and what is known not to be
reproduced exactly. Needs the "retrieval" extra; mine and score need a GPU in practice.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence

STEPS = {
    "fetch": "fetch",
    "sets": "evalsets",
    "pairs": "sources",
    "mine": "mine",
    "score": "teacher",
    "assemble": "assemble",
    "paired": "paired",
}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the step named by the first argument with the rest of the arguments."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in STEPS:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)

    module = importlib.import_module(f".{STEPS[arguments[0]]}", __name__)
    module.main(arguments[1:])
