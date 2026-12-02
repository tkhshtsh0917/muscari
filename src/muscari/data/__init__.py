"""Dataset rows to ``(kind, text)`` pairs: columns and prompts, deduplication and the held-out split."""

from .benchmarks import BENCHMARKS
from .columns import TextColumn, prompt_of_kind
from .rows import FILE_LOADERS, load_rows, public_name
from .texts import SPLITS, is_holdout, iter_texts, repeat_texts

__all__ = [
    "BENCHMARKS",
    "FILE_LOADERS",
    "SPLITS",
    "TextColumn",
    "is_holdout",
    "iter_texts",
    "load_rows",
    "prompt_of_kind",
    "public_name",
    "repeat_texts",
]
