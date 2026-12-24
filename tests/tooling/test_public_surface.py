"""The public names and options are those listed, so that removing or renaming one shows in a diff.

``public_surface.txt`` holds every name in the ``__all__`` of a muscari package with the parameters of
the callables (name, kind and whether it has a default), and every option of the ``muscari``
subcommands and of the scripts in ``examples`` with its action, its ``nargs``, whether it is required
and its choices. A deliberate change updates the file:

    python tests/tooling/test_public_surface.py --write
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import pkgutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LISTED = Path(__file__).with_name("public_surface.txt")
SCRIPTS = (
    "train_sae_head.py",
    "train_vocabulary_head.py",
    "use_retriever.py",
    "use_sae.py",
    "search_engine.py",
    "search_lucene.py",
    "adapt_bidirectional.py",
    "train_tiny.py",
)


KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "/",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "",
    inspect.Parameter.VAR_POSITIONAL: "*",
    inspect.Parameter.KEYWORD_ONLY: "kw:",
    inspect.Parameter.VAR_KEYWORD: "**",
}


def parameters_of(value: object) -> str:
    """The parameters of a callable as ``(a, b=, kw:c=, **d)``: kind and name, ``=`` where there is a default.

    Values that are not callable, or whose signature cannot be read, give an empty string.
    """
    if not callable(value):
        return ""

    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):
        return ""
    names = [
        f"{KINDS[parameter.kind]}{name}{'=' if parameter.default is not parameter.empty else ''}"
        for name, parameter in signature.parameters.items()
    ]
    return f"({', '.join(names)})"


def exported_names() -> list[str]:
    """``package.name`` and the parameters of a callable, for every name in the ``__all__`` of a muscari package."""
    import muscari

    found = []
    packages = [module.name for module in pkgutil.walk_packages(muscari.__path__, "muscari.") if module.ispkg]
    for package in ["muscari", *packages]:
        module = importlib.import_module(package)
        found += [f"{package}.{name}{parameters_of(getattr(module, name))}" for name in getattr(module, "__all__", [])]

    return sorted(found)


def options_of(command: str, parser: argparse.ArgumentParser) -> list[str]:
    """One line per option: the command, the option strings, the action, ``nargs``, ``required`` and the choices."""
    lines = []
    for action in parser._actions:  # argparse keeps no public list of its options
        if not action.option_strings or isinstance(action, argparse._HelpAction):
            continue
        line = f"{command} {' '.join(sorted(action.option_strings))} action={type(action).__name__.strip('_')}"
        line += f" nargs={action.nargs}" if action.nargs is not None else ""
        line += " required" if action.required else ""
        line += f" choices={'|'.join(map(str, action.choices))}" if action.choices else ""
        lines.append(line)

    return lines


def script_parser(path: Path) -> argparse.ArgumentParser:
    """The ``build_parser()`` of a script in ``examples``, loaded from its file."""
    spec = importlib.util.spec_from_file_location(f"muscari_surface_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def all_options() -> list[str]:
    """The options of every ``muscari`` subcommand and every script in ``examples``."""
    from muscari.cli.main import COMMANDS

    lines = []
    for name, command in COMMANDS.items():
        module = importlib.import_module(f"muscari.cli.{command.module}")
        lines += options_of(f"muscari {name}", module.build_parser())

    sys.path.insert(0, str(ROOT / "examples"))
    try:
        from train_retriever.options import build_parser

        lines += options_of("examples/train_retriever", build_parser())
    finally:
        sys.path.remove(str(ROOT / "examples"))
    for script in SCRIPTS:
        lines += options_of(f"examples/{script}", script_parser(ROOT / "examples" / script))

    return sorted(lines)


def surface() -> list[str]:
    return ["# names", *exported_names(), "# options", *all_options()]


def test_the_public_names_and_options_are_those_listed() -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("peft")

    listed = LISTED.read_text(encoding="utf-8").splitlines()

    assert surface() == listed, "the public interface changed: update public_surface.txt and CHANGELOG.md"


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    LISTED.write_text("\n".join(surface()) + "\n", encoding="utf-8")
