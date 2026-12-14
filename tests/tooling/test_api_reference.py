"""The API reference and the packages' public names agree, and the public surface changes only on purpose.

The public interface is what the documentation describes (CHANGELOG). Its Python part is the set of
objects the API reference renders with ``::: path`` directives; ``public_api.txt`` holds that set, so a
name added, renamed or removed shows up in a diff of that file. Constants are left to the pages' prose.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "reference" / "api"
LISTED = Path(__file__).with_name("public_api.txt")
PACKAGES = ("muscari", "muscari.data", "muscari.encoding", "muscari.sae", "muscari.analysis", "muscari.heads")
EXPERIMENTAL = (
    "muscari.heads.decoder.DecoderTransformer",
    "muscari.heads.decoder.bidirectional_mask",
    "muscari.sae.trainers.saelens_config.SAELensTrainerConfig",
    "muscari.sae.trainers.saelens.train_with_saelens",
    "muscari.sae.conversion.save_saelens_sae",
)


def documented() -> list[str]:
    """The paths the API reference renders, sorted."""
    pattern = re.compile(r"^:::\s+(\S+)", re.MULTILINE)
    return sorted({path for page in PAGES.glob("*.md") for path in pattern.findall(page.read_text(encoding="utf-8"))})


def resolve(path: str) -> Any:
    """The object a dotted path names: the longest importable module, then attributes."""
    parts = path.split(".")
    for end in range(len(parts), 0, -1):
        try:
            found: Any = importlib.import_module(".".join(parts[:end]))
        except ImportError:
            continue
        for name in parts[end:]:
            found = getattr(found, name)
        return found

    raise ImportError(path)


def test_every_documented_path_names_an_object() -> None:
    missing = []
    for path in documented():
        try:
            resolve(path)
        except (ImportError, AttributeError):
            missing.append(path)

    assert missing == []


def test_the_documented_paths_are_those_listed() -> None:
    listed = [line for line in LISTED.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]

    assert documented() == listed, "the public API changed: update tests/tooling/public_api.txt and CHANGELOG.md"


@pytest.mark.parametrize("package", PACKAGES)
def test_every_exported_function_and_class_is_documented(package: str) -> None:
    rendered = {id(resolve(path)) for path in documented()}
    module = importlib.import_module(package)
    names = [name for name in module.__all__ if callable(getattr(module, name)) and not name.isupper()]

    assert [name for name in names if id(getattr(module, name)) not in rendered] == []


@pytest.mark.parametrize("path", EXPERIMENTAL)
def test_an_experimental_part_says_so(path: str) -> None:
    assert path in documented()
    assert "Experimental:" in (resolve(path).__doc__ or "")
