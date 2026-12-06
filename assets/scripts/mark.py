"""The muscari mark, as SVG.

A flower spike of bells on a hexagonal grid. Filled bells are the dimensions of a sparse vector that have a
weight, the hollow ones its zeros. Flat colours only, so that it reads on light and dark backgrounds and at
small sizes. Imported by ``make_logo.py`` and ``make_social_preview.py``.
"""

from __future__ import annotations

ROWS = (1, 2, 3, 4, 3)
COLOURS = ("#c9bcff", "#a1a8ff", "#7681ff", "#4f5cf0", "#3b42c9")  # one per row, pale at the top
WHITE = ("#ffffff",) * len(ROWS)  # for a coloured ground, such as the header of the documentation
HOLLOW = frozenset({(1, 0), (2, 2), (3, 1)})  # (row, index) of the bells drawn as outlines
GREEN = "#2fb67c"
RADIUS, STEP_X, STEP_Y = 17.0, 38.0, 33.0
SIZE = 256


def bell(x: float, y: float, colour: str, hollow: bool) -> str:
    """One bell: a filled circle, or the outline of one for a zero."""
    if hollow:
        return f'<circle cx="{x:g}" cy="{y:g}" r="{RADIUS - 3:g}" fill="none" stroke="{colour}" stroke-width="6"/>'

    return f'<circle cx="{x:g}" cy="{y:g}" r="{RADIUS:g}" fill="{colour}"/>'


def mark(x0: float = 0.0, y0: float = 0.0, scale: float = 1.0, colours: tuple[str, ...] = COLOURS) -> str:
    """The mark as an SVG group, in a ``SIZE`` x ``SIZE`` box placed at (x0, y0) and scaled; ``colours`` has one per row."""
    parts = [
        f'<g transform="translate({x0:g} {y0:g}) scale({scale:g})">',
        f'<path d="M128 178 L 128 246" stroke="{GREEN}" stroke-width="10" stroke-linecap="round" fill="none"/>',
        f'<path d="M129 240 C 150 236, 174 214, 182 186 C 160 192, 140 212, 129 240 Z" fill="{GREEN}"/>',
    ]

    for row, count in enumerate(ROWS):
        y = 30 + row * STEP_Y
        for index in range(count):
            x = SIZE / 2 + (index - (count - 1) / 2) * STEP_X
            parts.append(bell(x, y, colours[row], (row, index) in HOLLOW))

    parts.append("</g>")
    return "\n".join(parts)
