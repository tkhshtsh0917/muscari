"""``options.json``: the options a run was started with, so that a second start cannot continue another run.

A run started again in the same folder reuses ``before.json`` and continues from its checkpoint.
With other options that would train one model and describe another in ``results.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

from muscari.data import public_name

# What a second start may change: where it writes, what it runs on, what it prints first, how the
# batch is split to fit the memory (the gradients are the same), and how the divergence guard
# watches and which checkpoints it keeps (training is the same).
NOT_COMPARED = (
    "out_dir",
    "device",
    "diagnose",
    "diagnose_only",
    "mini_batch_size",
    "divergence_guard",
    "guard_window",
    "guard_ratio",
    "guard_min_gap",
    "guard_keep",
)


def _recorded(value: Any) -> Any:
    """A value as it is recorded: a local path by its last component, so that no directory layout is kept."""
    if isinstance(value, str):
        return public_name(value)
    if isinstance(value, list):
        return [_recorded(item) for item in value]

    return value


def options_of(args: argparse.Namespace) -> dict[str, Any]:
    """The options that make a run what it is, in the form ``options.json`` holds."""
    given = {name: value for name, value in vars(args).items() if name not in NOT_COMPARED}
    given = json.loads(json.dumps(given, ensure_ascii=False, default=str))
    return {name: _recorded(value) for name, value in given.items()}


def check_options(args: argparse.Namespace, out: Path) -> None:
    """Stop if ``out`` was started with other options.

    Files are compared by name, not by content. An option the earlier start did not know is not
    compared. A folder with a checkpoint and no ``options.json`` (a run of an earlier version, or
    one whose record was deleted) continues with a warning.

    Raises:
        SystemExit: an option differs from the one recorded.
    """
    path = out / "options.json"
    if not path.exists():
        if (out / "before.json").exists() or (out / "checkpoints").is_dir():
            warnings.warn(f"{out} holds a run without options.json; it continues unchecked.", stacklevel=2)
        return

    before = {name: _recorded(value) for name, value in json.loads(path.read_text(encoding="utf-8")).items()}
    given = options_of(args)
    changed = [name for name in sorted(given.keys() & before.keys()) if given[name] != before[name]]
    if changed:
        shown = ", ".join(f"{name}: {before[name]!r} -> {given[name]!r}" for name in changed)
        raise SystemExit(
            f"{out} was started with other options ({shown}). Use another --out-dir, "
            f"or delete {path.name} there to continue that run under the new options."
        )


def record_options(args: argparse.Namespace, out: Path) -> None:
    """Write ``options.json`` unless the run has one; call it once the data and the model could be read."""
    path = out / "options.json"
    if not path.exists():
        path.write_text(json.dumps(options_of(args), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
