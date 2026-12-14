"""The API reference and the packages' public names agree, and the public surface changes only on purpose.

The upgrade page defines the public interface; one part of it is the set of objects the API reference
renders with ``::: path`` directives. ``public_api.txt`` holds that set, so a name added, renamed or
removed shows up in a diff of that file. Constants are left to the pages' prose.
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
# The experimental parts that are objects of their own; each says so in its docstring and is named on the
# upgrade page's list. Experimental arguments of stable objects are named in those objects' docstrings.
EXPERIMENTAL = (
    "muscari.heads.decoder.DecoderTransformer",
    "muscari.heads.decoder.bidirectional_mask",
    "muscari.sae.trainers.saelens_config.SAELensTrainerConfig",
    "muscari.sae.trainers.saelens.train_with_saelens",
    "muscari.sae.conversion.save_saelens_sae",
    "muscari.heads.capacity.TermCapacity",
    "muscari.heads.scores.token_energy",
    "muscari.heads.vocabulary.calibration.estimate_energy_center",
)
# Every file that uses the word: a new one must either mark a part on the list above (and the upgrade
# page) or use the word in another sense, which is then a change to look at.
MENTIONS = {
    "CHANGELOG.md",
    "README.md",
    "docs/concepts/methods.md",
    "docs/getting-started/upgrade.md",
    "docs/guides/decoder-models.md",
    "docs/guides/recipes.md",
    "docs/guides/train-retriever.md",
    "docs/guides/train-sae.md",
    "docs/guides/vocabulary-head.md",
    "docs/measurements/capacity.md",
    "docs/measurements/index.md",
    "docs/measurements/probability-head.md",
    "docs/reference/api/heads.md",
    "docs/reference/api/sae.md",
    "examples/train_retriever/options.py",
    "examples/train_retriever/recipes/README.md",
    "examples/train_tiny.py",
    "examples/train_vocabulary_head.py",
    "src/muscari/cli/import_sae.py",
    "src/muscari/cli/train_sae_parser.py",
    "src/muscari/heads/capacity.py",
    "src/muscari/heads/decoder.py",
    "src/muscari/heads/scores.py",
    "src/muscari/heads/vocabulary/build.py",
    "src/muscari/heads/vocabulary/calibration.py",
    "src/muscari/heads/vocabulary/pooling.py",
    "src/muscari/sae/conversion.py",
    "src/muscari/sae/trainers/saelens.py",
    "src/muscari/sae/trainers/saelens_config.py",
}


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


@pytest.mark.parametrize("path", EXPERIMENTAL)
def test_an_experimental_part_is_on_the_upgrade_pages_list(path: str) -> None:
    upgrade = (ROOT / "docs" / "getting-started" / "upgrade.md").read_text(encoding="utf-8")
    listed = upgrade[upgrade.index("**Experimental parts**") : upgrade.index("**Results.**")]

    assert f"{path.rsplit('.', 1)[1]}`" in listed


def test_the_word_experimental_is_used_where_it_is_listed() -> None:
    files = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "src").rglob("*.py")]
    files += [path for path in (ROOT / "examples").rglob("*") if path.suffix in {".py", ".md", ".args"}]
    found = {
        str(path.relative_to(ROOT)) for path in files if "experimental" in path.read_text(encoding="utf-8").lower()
    }

    assert found == MENTIONS
