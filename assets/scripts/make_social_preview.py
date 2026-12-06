"""Write the social preview of the repository (1280 x 640) as SVG: the mark, the name and a sparse vector.

    python assets/scripts/make_social_preview.py assets/social-preview.svg
    rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png

The text is set in Inter, which has to be installed where the PNG is rendered. The bars come from a seeded
random generator, so the same command gives the same image. An existing file is not overwritten unless
``--force`` is given.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from mark import COLOURS, mark

WIDTH, HEIGHT = 1280, 640
BACKGROUND = "#0f1230"
TEXT_X = 604
SEED = 20261206


def sparse_bars(rng: random.Random, y: int, width: int) -> list[str]:
    """A sparse vector of 64 dimensions: zeros as short ticks, nine weights as bars in the mark's colours."""
    count = 64
    gap = width / count
    active = set(rng.sample(range(count), 9))
    bars = []

    for index in range(count):
        x = TEXT_X + index * gap
        if index in active:
            height = 14 + 44 * rng.random()
            colour = COLOURS[rng.randrange(1, 4)]
            bars.append(
                f'<rect x="{x:.1f}" y="{y - height:.1f}" width="{gap * 0.6:.1f}" height="{height:.1f}" '
                f'rx="2.5" fill="{colour}"/>'
            )
        else:
            bars.append(
                f'<rect x="{x:.1f}" y="{y - 3}" width="{gap * 0.6:.1f}" height="3" rx="1.5" fill="#ffffff" opacity="0.18"/>'
            )
    return bars


def chips(y: int, labels: tuple[str, ...]) -> list[str]:
    """Outlined labels in a row."""
    parts, x = [], TEXT_X
    for label in labels:
        width = int(len(label) * 12.4 + 36)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="40" rx="20" fill="none" stroke="#7681ff" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + width / 2:g}" y="{y + 27}" text-anchor="middle" font-family="Inter" font-weight="500" '
            f'font-size="21" fill="#dfe2ff">{label}</text>'
        )
        x += width + 14
    return parts


def svg() -> str:
    """The whole SVG document of the preview."""
    text = 'font-family="Inter" font-size="31" fill="#c9cdf6"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
        mark(x0=72, y0=80, scale=1.875),
        f'<text x="{TEXT_X - 4}" y="246" font-family="Inter Display" font-weight="700" font-size="136" '
        'letter-spacing="-3" fill="#ffffff">muscari</text>',
        f'<text x="{TEXT_X}" y="304" {text}>Learned sparse retrieval,</text>',
        f'<text x="{TEXT_X}" y="344" {text}>built on Sentence Transformers</text>',
        *sparse_bars(random.Random(SEED), 450, 580),
        *chips(484, ("SAE heads", "vocabulary heads", "SAE training")),
        f'<text x="{TEXT_X}" y="580" font-family="Inter" font-size="21" fill="#8f95cf">github.com/tkhshtsh0917/muscari</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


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
