"""Build the documentation site into ``site/`` and fail on anything a reader would trip over.

Zensical's strict mode aborts on unresolved links, anchors and cross-references. It prints the
warnings of the docstring parser (a documented parameter that the signature lacks, for example)
without failing, so this script fails on those as well.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCSTRING_WARNING = "griffe:"


def docstring_warnings(output: str) -> list[str]:
    """The lines of a build's output that report a docstring problem."""
    lines = [line.strip() for line in output.splitlines()]

    return [line for line in lines if line.startswith(DOCSTRING_WARNING)]


def main() -> None:
    """Exit nonzero when the build fails or a docstring warning was printed."""
    build = subprocess.run(
        ["zensical", "build", "--clean", "--strict"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(build.stdout, end="")

    if build.returncode != 0:
        raise SystemExit(build.returncode)

    warnings = docstring_warnings(build.stdout)
    if warnings:
        raise SystemExit(f"{len(warnings)} docstring warning(s); the site was built but is not accepted.")


if __name__ == "__main__":
    main()
