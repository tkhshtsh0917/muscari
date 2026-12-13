"""The command line shared by the scripts that draw the assets, and the writing of their files.

Imported by ``make_logo.py``, ``make_wordmark.py`` and ``make_social_preview.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def output_parser(doc: str) -> argparse.ArgumentParser:
    """A parser with the arguments every drawing script takes.

    Args:
        doc: The docstring of the script; its first line becomes the description.

    Returns:
        The parser, with ``out`` and ``--force`` declared.
    """
    parser = argparse.ArgumentParser(description=doc.splitlines()[0], allow_abbrev=False)
    parser.add_argument("out", type=Path, help="the SVG file to write")
    parser.add_argument("--force", action="store_true", help="overwrite the file if it exists")

    return parser


def write_svg(parser: argparse.ArgumentParser, out: Path, text: str, force: bool) -> None:
    """Write ``text`` to ``out`` with Unix line ends, so the file is the same on every system.

    Args:
        parser: The parser of the script, used to report the error.
        out: The file to write.
        text: The SVG document.
        force: Overwrite ``out`` if it exists.

    Raises:
        SystemExit: ``out`` exists and ``force`` is false (reported through ``parser.error``).
    """
    if out.exists() and not force:
        parser.error(f"{out} exists; pass --force to overwrite it")

    out.write_text(text, encoding="utf-8", newline="\n")
