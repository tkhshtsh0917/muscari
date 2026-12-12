"""Regression checks for portable, self-contained public documentation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the development checker against an isolated public document tree."""
    script = Path(__file__).resolve().parents[2] / "scripts" / "check_public.py"
    spec = importlib.util.spec_from_file_location("muscari_public_check", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    for name in module.PUBLIC_DOCS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Public documentation\n")
    return module


def test_required_payloads_exist_in_the_checkout() -> None:
    """The artifact audit must name files of the current layout, or every build fails it."""
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "check_public.py"
    spec = importlib.util.spec_from_file_location("muscari_public_check_payloads", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    missing = [name for name in module.WHEEL_PAYLOAD if not (root / "src" / name).is_file()]
    missing += [name for name in sorted(module.SDIST_PAYLOAD | module.PUBLIC_DOCS) if not (root / name).is_file()]

    assert missing == []


def test_relative_navigation_is_portable(audit: ModuleType) -> None:
    (audit.ROOT / "README.md").write_text("[Examples](examples/README.md)\n[Design](docs/design.md)\n")
    (audit.ROOT / "docs/design.md").write_text("[Usage](../README.md)\n")

    assert audit.inspect_public(audit.public_files()) == []


def test_personal_path_is_rejected(audit: ModuleType) -> None:
    personal_path = "/".join(["", "Users", "example-user", "notes", "README.md"])
    errors = audit.inspect_text("README.md", personal_path.encode())

    assert any("machine-specific" in error for error in errors)


def test_missing_document_is_rejected(audit: ModuleType) -> None:
    (audit.ROOT / "examples/README.md").unlink()
    errors = audit.inspect_public(audit.public_files())

    assert "missing public document: examples/README.md" in errors


def test_existing_but_unpublished_link_is_rejected(audit: ModuleType) -> None:
    hidden = audit.ROOT / "local-note.md"
    hidden.write_text("Private notes\n")
    (audit.ROOT / "README.md").write_text("[Details](local-note.md)\n")
    files = [path for path in audit.public_files() if path != hidden]
    errors = audit.inspect_public(files)

    assert any("link target is not published" in error for error in errors)


def test_link_outside_checkout_is_rejected(audit: ModuleType) -> None:
    (audit.ROOT / "README.md").write_text("[Details](../personal-note.md)\n")
    errors = audit.inspect_public(audit.public_files())

    assert any("outside public root" in error for error in errors)


def test_display_math_is_not_a_link_but_surrounding_links_are_checked(audit: ModuleType) -> None:
    formula = "$$\n" + r"\operatorname{sg}[\sigma(z-F)](z-F)" + "\n$$\n"
    valid = formula + "\n[Design](docs/design/pipeline.md)\n"

    assert audit.inspect_text("README.md", valid.encode(), published=audit.PUBLIC_DOCS) == []

    invalid = valid + "\n[Missing](missing.md)\n" + formula
    errors = audit.inspect_text("README.md", invalid.encode(), published=audit.PUBLIC_DOCS)

    assert errors == ["README.md: link target is not published missing.md"]


def test_display_math_does_not_hide_personal_paths(audit: ModuleType) -> None:
    personal_path = "/".join(["", "Users", "example-user", "notes", "README.md"])
    text = f"$$\n{personal_path}\n$$\n"
    errors = audit.inspect_text("README.md", text.encode(), published=audit.PUBLIC_DOCS)

    assert any("machine-specific" in error for error in errors)


@pytest.mark.parametrize("prefix", ["", "muscari-0.1.2.dist-info/licenses/"])
def test_artifact_license_metadata_and_payloads_match_source(audit: ModuleType, prefix: str) -> None:
    metadata = (
        b"Metadata-Version: 2.4\nLicense-Expression: Apache-2.0\nLicense-File: LICENSE\nLicense-File: NOTICE.md\n\n"
    )
    entries = {prefix + name: (audit.ROOT / name).read_bytes() for name in ("LICENSE", "NOTICE.md")}

    assert audit.inspect_license_metadata("artifact", metadata, entries, prefix) == []


@pytest.mark.parametrize(
    "defect,expected",
    [
        ("expression", "incorrect License-Expression"),
        ("declaration", "License-File must declare"),
        ("missing", "missing license payload NOTICE.md"),
        ("modified", "license payload differs from source LICENSE"),
    ],
)
def test_artifact_license_defects_are_rejected(audit: ModuleType, defect: str, expected: str) -> None:
    metadata = (
        b"Metadata-Version: 2.4\nLicense-Expression: Apache-2.0\nLicense-File: LICENSE\nLicense-File: NOTICE.md\n\n"
    )
    entries = {name: (audit.ROOT / name).read_bytes() for name in ("LICENSE", "NOTICE.md")}
    if defect == "expression":
        metadata = metadata.replace(b"Apache-2.0", b"MIT")
    elif defect == "declaration":
        metadata = metadata.replace(b"License-File: NOTICE.md\n", b"")
    elif defect == "missing":
        del entries["NOTICE.md"]
    else:
        entries["LICENSE"] = b"A changed license body"

    errors = audit.inspect_license_metadata("artifact", metadata, entries, "")

    assert any(expected in error for error in errors)
