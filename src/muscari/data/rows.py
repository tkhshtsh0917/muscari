"""Load dataset rows from the Hugging Face Hub or from local files."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

FILE_LOADERS = {".jsonl": "json", ".json": "json", ".parquet": "parquet", ".csv": "csv", ".txt": "text"}


def _load_parts(
    dataset: str | None,
    subsets: Sequence[str] | None,
    data_files: Sequence[str] | None,
    split: str,
) -> list[Any]:
    from datasets import load_dataset

    if not data_files:
        configurations: Sequence[str | None] = subsets or [None]
        return [load_dataset(dataset, name, split=split) for name in configurations]

    loaders = {FILE_LOADERS.get(Path(name).suffix.lower()) for name in data_files}
    if None in loaders or len(loaders) != 1:
        raise ValueError(f"--data-files must share one extension out of {sorted(FILE_LOADERS)}.")

    return [load_dataset(loaders.pop(), data_files=list(data_files), split="train")]


def load_rows(
    *,
    dataset: str | None,
    subsets: Sequence[str] | None,
    data_files: Sequence[str] | None,
    split: str,
    column_names: Sequence[str],
    seed: int,
) -> Iterable[dict[str, Any]]:
    """Load rows, keep the wanted columns and shuffle the row order.

    Local ``data_files`` take precedence over ``dataset``. Several subsets are concatenated
    before shuffling so that training does not walk through them one after another.

    Raises:
        ValueError: on an unsupported file extension, mixed file types, or when none of the
            requested columns exists.
    """
    from datasets import concatenate_datasets

    parts = _load_parts(dataset, subsets, data_files, split)
    wanted = [part.select_columns([name for name in column_names if name in part.column_names]) for part in parts]

    if not any(part.column_names for part in wanted):
        raise ValueError(f"None of the columns {list(column_names)} exists in the data.")

    rows: Iterable[dict[str, Any]] = concatenate_datasets(wanted).shuffle(seed=seed)
    return rows


def public_name(name: str) -> str:
    """Record a local path by its last component so that outputs carry no directory layout."""
    return Path(name).name if Path(name).exists() else name
