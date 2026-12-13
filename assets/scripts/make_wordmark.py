"""Write the horizontal logo, the mark with the word "muscari" beside it, as an SVG.

    python assets/scripts/make_wordmark.py assets/wordmark.svg
    python assets/scripts/make_wordmark.py --dark assets/wordmark-dark.svg   # for a dark ground

The two files are fixed in colour, and the README chooses between them with a ``picture`` element; GitHub picks
the one for its light or dark theme, and other sites show the light one. An existing file is not overwritten
unless ``--force`` is given.
"""

from __future__ import annotations

from letters import OVERHANG, WIDTH, word
from mark import COLOUR, LEAF, ON_DARK, SIZE, Palette, mark
from output import output_parser, write_svg

INK, INK_ON_DARK = "#0c1028", "#ffffff"
WORD_X, WORD_Y, WORD_SCALE = 172.0, 34.0, 0.91  # the baseline of the letters is at y = 125
DRAWN_LEFT = LEAF[0][0]  # the mark starts at the tip of its left leaf
DRAWN_RIGHT = WORD_X + (WIDTH + OVERHANG) * WORD_SCALE
LOCKUP_WIDTH = round(DRAWN_RIGHT + DRAWN_LEFT)  # the same margin on both sides


def lockup(palette: Palette = COLOUR, ink: str = INK) -> str:
    """The mark and the word as SVG elements in a ``LOCKUP_WIDTH`` x ``SIZE`` box."""
    return f"{mark(palette)}\n{word(WORD_X, WORD_Y, WORD_SCALE, ink)}"


def svg(dark: bool = False) -> str:
    """The whole SVG document of the horizontal logo.

    Args:
        dark: The tones for a dark ground: a pale mark and white letters.
    """
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LOCKUP_WIDTH} {SIZE}" '
        f'width="{LOCKUP_WIDTH}" height="{SIZE}" role="img">'
    )
    body = lockup(ON_DARK, INK_ON_DARK) if dark else lockup()

    return f"{head}\n<title>muscari</title>\n{body}\n</svg>\n"


def main() -> None:
    """Read the command line and write the file."""
    parser = output_parser(__doc__)
    parser.add_argument("--dark", action="store_true", help="the tones for a dark ground")
    args = parser.parse_args()

    write_svg(parser, args.out, svg(args.dark), args.force)


if __name__ == "__main__":
    main()
