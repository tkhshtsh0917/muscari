"""Write the social preview of the repository, 1280 x 640, as an SVG.

    python assets/scripts/make_social_preview.py assets/social-preview.svg
    rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png

The horizontal logo on a white ground with one line under it. The line is set in Inter, which has to be
installed where the PNG is rendered; Helvetica and Arial are the fallbacks. An existing file is not
overwritten unless ``--force`` is given.
"""

from __future__ import annotations

from make_wordmark import LOCKUP_WIDTH, lockup
from mark import SIZE
from output import output_parser, write_svg

WIDTH, HEIGHT = 1280, 640
SCALE = 1.6
LOGO_Y = 150.0
CAPTION = "Learned sparse retrieval, built on Sentence Transformers"
CAPTION_Y, CAPTION_SIZE, CAPTION_COLOUR = 482, 40, "#484961"


def svg() -> str:
    """The whole SVG document of the preview: the logo centred, the caption centred under it.

    Raises:
        ValueError: The logo at ``SCALE`` would reach the caption.
    """
    logo_x = (WIDTH - LOCKUP_WIDTH * SCALE) / 2  # the box has equal margins, so this centres what is drawn

    if LOGO_Y + SIZE * SCALE > CAPTION_Y - CAPTION_SIZE:
        raise ValueError("the logo would reach the caption; lower SCALE or move the caption")

    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'width="{WIDTH}" height="{HEIGHT}" role="img">',
            "<title>muscari</title>",
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
            f'<g transform="translate({logo_x:g} {LOGO_Y:g}) scale({SCALE:g})">',
            lockup(),
            "</g>",
            f'<text x="{WIDTH / 2:g}" y="{CAPTION_Y}" text-anchor="middle" font-size="{CAPTION_SIZE}" '
            f'fill="{CAPTION_COLOUR}" font-family="Inter, Helvetica, Arial, sans-serif">{CAPTION}</text>',
            "</svg>\n",
        ]
    )


def main() -> None:
    """Read the command line and write the file."""
    parser = output_parser(__doc__)
    args = parser.parse_args()

    write_svg(parser, args.out, svg(), args.force)


if __name__ == "__main__":
    main()
