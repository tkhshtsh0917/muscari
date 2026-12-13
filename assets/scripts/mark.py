"""The muscari mark, as SVG.

A spike of round bells over a pair of strap leaves, in two flat tones and a few large shapes, so that it reads
on light and dark grounds. The bell at the tip is pale, as on the plant. One bell is a ring: a filled bell is a
dimension of a sparse vector that has a weight, the ring one of its zeros. The outline holds at 16 pixels; the
hole of the ring shows from about 24. Imported by ``make_logo.py``, ``make_wordmark.py`` and, through the
latter, ``make_social_preview.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SIZE = 160
ROWS = (1, 2, 3)  # bells per row, from the tip down
TIP, RING = (0, 0), (1, 0)  # (row, index) of the pale bell and of the ring
RADIUS, GAP, TOP = 15.5, 4.0, 7.0
RING_WIDTH = 6.4
LEAF = ((18.0, 92.0), (76.0, 126.0), (76.0, 154.0), (18.0, 116.0))  # the left leaf; the right one mirrors it
CORNER = 4.0


@dataclass(frozen=True)
class Palette:
    """The two tones of the mark: the bells and leaves, and the bell at the tip."""

    deep: str
    tip: str


COLOUR = Palette(deep="#3f46d6", tip="#98a2ff")
ON_COLOUR = Palette(deep="#ffffff", tip="#c9ceff")  # on a coloured ground, such as the documentation's header
ON_DARK = Palette(deep="#aab3ff", tip="#ffffff")  # on a dark ground


def number(value: float) -> str:
    """A coordinate with at most one decimal and no trailing zero."""
    return f"{round(value, 1):g}"


def rounded(points: tuple[tuple[float, float], ...], radius: float) -> str:
    """The path of a polygon whose corners are rounded by quadratic curves of about ``radius``."""
    parts = []

    for index, (x, y) in enumerate(points):
        (before_x, before_y), (after_x, after_y) = points[index - 1], points[(index + 1) % len(points)]
        to_before, to_after = math.hypot(before_x - x, before_y - y), math.hypot(after_x - x, after_y - y)
        cut = min(radius, to_before / 2, to_after / 2)

        start = f"{number(x + (before_x - x) * cut / to_before)} {number(y + (before_y - y) * cut / to_before)}"
        end = f"{number(x + (after_x - x) * cut / to_after)} {number(y + (after_y - y) * cut / to_after)}"
        move = "M" if index == 0 else "L"
        parts.append(f"{move}{start} Q{number(x)} {number(y)} {end}")

    return " ".join(parts) + " Z"


def circle(x: float, y: float, radius: float) -> str:
    """The path of a full circle, as two arcs."""
    arc = f"a{number(radius)} {number(radius)} 0 1 0"
    return f"M{number(x - radius)} {number(y)} {arc} {number(2 * radius)} 0 {arc} {number(-2 * radius)} 0 Z"


def bell(row: int, index: int) -> str:
    """One bell as a path: a disc, or for the ring a disc with a hole (filled with the even-odd rule)."""
    step = 2 * RADIUS + GAP
    x = SIZE / 2 + (index - (ROWS[row] - 1) / 2) * step
    y = TOP + RADIUS + row * step * math.sqrt(3) / 2

    if (row, index) == RING:
        return f"{circle(x, y, RADIUS)} {circle(x, y, RADIUS - RING_WIDTH)}"

    return circle(x, y, RADIUS)


def mark(palette: Palette = COLOUR) -> str:
    """The mark as SVG elements in a ``SIZE`` x ``SIZE`` box.

    The elements carry the classes ``deep`` and ``tip``, which ``dark_scheme`` restyles.
    """
    mirrored = tuple((SIZE - x, y) for x, y in reversed(LEAF))
    deep = [bell(row, index) for row, count in enumerate(ROWS) for index in range(count) if (row, index) != TIP]
    deep += [rounded(LEAF, CORNER), rounded(mirrored, CORNER)]

    return "\n".join(
        [
            f'<path class="tip" fill="{palette.tip}" d="{bell(*TIP)}"/>',
            f'<path class="deep" fill="{palette.deep}" fill-rule="evenodd" d="{" ".join(deep)}"/>',
        ]
    )


def dark_scheme() -> str:
    """A style element that switches the mark to the tones for a dark ground under a dark colour scheme.

    Browsers differ in whether such an image follows the colour scheme of the system or that of the page around
    it, so this is for the favicon, which sits in the browser's own tab strip, and not for images in a page.
    """
    rules = f".deep{{fill:{ON_DARK.deep}}}.tip{{fill:{ON_DARK.tip}}}"
    return f"<style>@media (prefers-color-scheme:dark){{{rules}}}</style>"
