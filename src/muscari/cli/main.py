"""The ``muscari`` command: one subcommand per module, imported only when it is used.

The commands that read a ``SparseEncoder`` need the ``retrieval`` extra; importing them lazily
keeps the others usable with the base install.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from typing import NamedTuple

from .. import __version__


class Command(NamedTuple):
    module: str
    help: str


COMMANDS = {
    "train-sae": Command("train_sae", "train an SAE on an encoder's token activations"),
    "eval-sae": Command("eval_sae", "evaluate an exported SAE on texts"),
    "inspect-sae": Command("inspect_sae", "list what each latent of an exported SAE responds to"),
    "probe-sae": Command("probe_sae", "rerank with the frozen encoder and an exported SAE, with nothing trained"),
    "import-sae": Command("import_sae", "wrap the weights of a Top-K SAE trained elsewhere in this format"),
    "eval-retriever": Command("eval_retriever", "rerank and retrieve with a sparse encoder, under caps"),
    "compare-runs": Command("compare_runs", "compare two sets of evaluation results on the same queries"),
    "graft-head": Command("graft_head", "put the language-model head of one checkpoint on another's encoder"),
}


def overview_parser() -> argparse.ArgumentParser:
    """The parser behind ``muscari --help``: the command list, without the commands' own options."""
    parser = argparse.ArgumentParser(
        prog="muscari",
        description="Parts for learned sparse retrieval with Sentence Transformers, and SAE training for encoders.",
        epilog="Run 'muscari <command> --help' for the options of a command.",
    )
    parser.add_argument("--version", action="version", version=f"muscari {__version__}")

    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    for name, command in COMMANDS.items():
        commands.add_parser(name, help=command.help, add_help=False)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of the ``muscari`` command."""
    arguments = list(sys.argv[1:] if argv is None else argv)

    if not arguments or arguments[0] not in COMMANDS:
        overview_parser().parse_args(arguments)  # prints help or an error and exits
        return

    module = importlib.import_module(f".{COMMANDS[arguments[0]].module}", __package__)
    module.run(module.build_parser().parse_args(arguments[1:]))
