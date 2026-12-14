"""Each experimental argument and option is marked where it is documented, and nothing else is.

The upgrade page lists the experimental parts. An argument of a stable callable that is experimental
must be named in the callable's "Experimental arguments" paragraph and on the upgrade page; an
experimental option must say so in its help, and an option whose help says so must be listed here.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys

import pytest
from test_public_surface import ROOT, script_parser

UPGRADE = ROOT / "docs" / "getting-started" / "upgrade.md"
PROBABILITY = ("probability_threshold", "temperature", "energy", "energy_center")
CAPACITY = ("capacity", "capacity_rate", "capacity_window")
ARGUMENTS = {
    "muscari.heads.vocabulary.pooling.VocabularyPooling": PROBABILITY + CAPACITY,
    "muscari.heads.vocabulary.build.build_vocabulary_encoder": PROBABILITY + CAPACITY,
    "muscari.heads.scores.token_scores": PROBABILITY,
}
VOCABULARY_OPTIONS = (
    "--probability-threshold",
    "--logit-temperature",
    "--energy",
    "--energy-center",
    "--capacity",
    "--capacity-rate",
    "--capacity-window",
)
# An option that is experimental as a whole, or one of whose values is: (where, option, value or None).
OPTIONS = {
    *(("examples/train_retriever", option, None) for option in VOCABULARY_OPTIONS),
    *(
        ("examples/train_retriever", option, None)
        for option in (
            "--bidirectional",
            "--no-bidirectional",
            "--lora-rank",
            "--lora-alpha",
            "--lora-dropout",
            "--lora-targets",
        )
    ),
    ("examples/train_vocabulary_head.py", "--probability-threshold", None),
    ("examples/train_tiny.py", "--trainer", "saelens"),
    ("muscari train-sae", "--trainer", "saelens"),
    ("muscari import-sae", "--layout", "qwen-scope"),
}


def resolve(path: str) -> object:
    """The object named by a dotted path whose last part is an attribute of a module."""
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def experimental_paragraph(docstring: str) -> set[str]:
    """The names in double backquotes in the paragraph that starts with "Experimental arguments"."""
    paragraph = docstring.split("Experimental arguments:", 1)[1].split("\n\n", 1)[0]
    return set(re.findall(r"``(\w+)``", paragraph))


def parsers() -> dict[str, argparse.ArgumentParser]:
    """The parsers of the places in ``OPTIONS``."""
    from muscari.cli.main import COMMANDS

    found = {
        f"muscari {name}": importlib.import_module(f"muscari.cli.{command.module}").build_parser()
        for name, command in COMMANDS.items()
    }
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        from train_retriever.options import build_parser

        found["examples/train_retriever"] = build_parser()
    finally:
        sys.path.remove(str(ROOT / "examples"))
    for script in ("train_tiny.py", "train_vocabulary_head.py"):
        found[f"examples/{script}"] = script_parser(ROOT / "examples" / script)

    return found


@pytest.mark.parametrize("path", sorted(ARGUMENTS))
def test_experimental_arguments_are_named_in_the_docstring_and_on_the_upgrade_page(path: str) -> None:
    pytest.importorskip("sentence_transformers")
    target = resolve(path)
    upgrade = UPGRADE.read_text(encoding="utf-8")

    parameters = set(inspect.signature(target).parameters)  # type: ignore[arg-type]

    assert set(ARGUMENTS[path]) <= parameters
    assert experimental_paragraph(inspect.getdoc(target) or "") == set(ARGUMENTS[path])
    assert [name for name in ARGUMENTS[path] if f"`{name}`" not in upgrade] == []


def test_experimental_options_say_so_and_only_they_do() -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("peft")

    marked = set()
    for where, parser in parsers().items():
        for action in parser._actions:  # argparse keeps no public list of its options
            help_text = action.help or ""
            if "experimental" not in help_text:
                continue
            value = re.search(r"([\w-]+) is experimental", help_text)
            marked |= {(where, option, value.group(1) if value else None) for option in action.option_strings}

    assert marked == OPTIONS
