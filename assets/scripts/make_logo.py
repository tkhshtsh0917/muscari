"""Write the muscari mark as a square SVG.

    python assets/scripts/make_logo.py assets/logo.svg
    rsvg-convert -w 512 -h 512 assets/logo.svg -o assets/logo.png

An existing file is not overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mark import SIZE, mark


def svg() -> str:
    """The whole SVG document of the mark."""
    head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">'
    return f"{head}\n{mark()}\n</svg>\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("out", type=Path, help="the SVG file to write")
    parser.add_argument("--force", action="store_true", help="overwrite the file if it exists")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        parser.error(f"{args.out} exists; pass --force to overwrite it")
    args.out.write_text(svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
