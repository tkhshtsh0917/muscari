"""The documentation build must reject docstring warnings that the site generator only prints."""

import importlib.util
from pathlib import Path


def load_script():
    script = Path(__file__).resolve().parents[2] / "scripts" / "build_docs.py"
    spec = importlib.util.spec_from_file_location("muscari_build_docs", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_docstring_warnings_are_found_among_other_output():
    output = "\n".join(
        [
            "Build started",
            "griffe: src/muscari/heads/routes.py:63: Parameter 'x' does not appear in the function signature",
            "  griffe: src/muscari/sae/model.py:10: No type or annotation for parameter 'y'",
            "No issues found",
        ]
    )

    assert len(load_script().docstring_warnings(output)) == 2


def test_a_clean_build_has_no_docstring_warnings():
    output = "Build started\nNo issues found\nBuild finished in 2.1s\n"

    assert load_script().docstring_warnings(output) == []
