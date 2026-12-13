"""Write the muscari mark as a square SVG.

    python assets/scripts/make_logo.py assets/logo.svg
    python assets/scripts/make_logo.py --white docs/assets/logo.svg       # the header of the documentation
    python assets/scripts/make_logo.py --adaptive docs/assets/favicon.svg  # lighter under a dark colour scheme
    rsvg-convert -w 512 -h 512 assets/logo.svg -o assets/logo.png

An existing file is not overwritten unless ``--force`` is given.
"""

from __future__ import annotations

from mark import COLOUR, ON_COLOUR, SIZE, dark_scheme, mark
from output import output_parser, write_svg


def svg(white: bool = False, adaptive: bool = False) -> str:
    """The whole SVG document of the mark.

    Args:
        white: White bells and leaves, for a coloured ground.
        adaptive: Add the style that switches to lighter tones under a dark colour scheme.
    """
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" '
        f'width="{SIZE}" height="{SIZE}" role="img">'
    )
    parts = [head, "<title>muscari</title>"]

    if adaptive:
        parts.append(dark_scheme())

    parts.append(mark(ON_COLOUR if white else COLOUR))
    return "\n".join(parts) + "\n</svg>\n"


def main() -> None:
    """Read the command line and write the file."""
    parser = output_parser(__doc__)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--white", action="store_true", help="white bells and leaves, for a coloured ground")
    variant.add_argument("--adaptive", action="store_true", help="lighter tones under a dark colour scheme")
    args = parser.parse_args()

    write_svg(parser, args.out, svg(args.white, args.adaptive), args.force)


if __name__ == "__main__":
    main()
