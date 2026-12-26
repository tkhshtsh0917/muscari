"""Each experimental option is marked in its help, and nothing else is."""

from __future__ import annotations

import argparse
import importlib
import re
import sys

import pytest
from test_public_surface import ROOT, script_parser

# An option that is experimental as a whole, or one of whose values is: (where, option, value or None).
OPTIONS = {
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
    ("examples/train_tiny.py", "--trainer", "saelens"),
    ("muscari train-sae", "--trainer", "saelens"),
    ("muscari import-sae", "--layout", "qwen-scope"),
}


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
    found["examples/train_tiny.py"] = script_parser(ROOT / "examples" / "train_tiny.py")

    return found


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
