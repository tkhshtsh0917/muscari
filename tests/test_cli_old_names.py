"""An option renamed in 0.2 is refused under its old name, not taken as an abbreviation of the new one."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from muscari.cli.main import COMMANDS, overview_parser

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_SCRIPTS = (
    "use_sae",
    "use_retriever",
    "search_engine",
    "train_sae_head",
    "train_vocabulary_head",
    "adapt_bidirectional",
)
IMPORT_SAE = [
    *("--weights", "w.safetensors"),
    *("--k", "4"),
    *("--model", "m"),
    *("--max-seq-length", "8"),
]


def command_parser(name: str):
    module = importlib.import_module(f"muscari.cli.{COMMANDS[name].module}")
    return module.build_parser()


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_no_command_takes_abbreviated_options(name):
    assert command_parser(name).allow_abbrev is False


def test_the_old_column_option_of_import_sae_is_refused(capsys):
    # Before 0.2 `--column` was repeated; taken as `--columns`, each one replaced the last.
    with pytest.raises(SystemExit):
        command_parser("import-sae").parse_args(
            [*IMPORT_SAE, "--out-dir", "o", "--column", "query", "--column", "text"]
        )

    assert "--column" in capsys.readouterr().err


def test_out_no_longer_names_a_directory(capsys):
    with pytest.raises(SystemExit):
        command_parser("import-sae").parse_args([*IMPORT_SAE, "--out", "o"])

    assert "--out" in capsys.readouterr().err


def test_the_new_names_still_parse():
    args = command_parser("import-sae").parse_args([*IMPORT_SAE, "--out-dir", "o", "--columns", "query", "text"])

    assert [column.name for column in args.columns] == ["query", "text"]
    assert args.out_dir == "o"


@pytest.mark.parametrize("name", EXAMPLE_SCRIPTS)
def test_no_example_script_takes_abbreviated_options(name):
    spec = importlib.util.spec_from_file_location(f"muscari_example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.build_parser().allow_abbrev is False


def test_the_retriever_recipe_refuses_out_for_its_directory(capsys):
    sys.path.insert(0, str(EXAMPLES))
    try:
        from train_retriever.options import build_parser
    finally:
        sys.path.remove(str(EXAMPLES))

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--head", "sae", "--model", "m", "--dataset", "d", "--out", "o"])

    assert "--out" in capsys.readouterr().err


def known_options() -> set[str]:
    """Every option of the commands, the retriever recipe and the example scripts."""
    parsers = [overview_parser(), *(command_parser(name) for name in COMMANDS)]
    sys.path.insert(0, str(EXAMPLES))
    try:
        from train_retriever.options import build_parser

        parsers.append(build_parser())
    finally:
        sys.path.remove(str(EXAMPLES))

    for name in EXAMPLE_SCRIPTS:
        spec = importlib.util.spec_from_file_location(f"muscari_example_{name}", EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parsers.append(module.build_parser())

    return {option for parser in parsers for action in parser._actions for option in action.option_strings}


def mentioned_options(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*[a-z0-9](?![a-z0-9-])", text))


def test_recipes_and_messages_name_only_options_that_exist():
    # The headers of the recipe files and the messages of the commands tell a user what to type.
    sources = sorted((EXAMPLES / "train_retriever" / "recipes").glob("*.args"))
    sources += sorted((EXAMPLES / "train_retriever").glob("*.py"))
    sources += sorted((Path(__file__).resolve().parents[1] / "src" / "muscari" / "cli").glob("*.py"))
    known = known_options()

    unknown = {
        f"{path.name}: {option}"
        for path in sources
        for option in mentioned_options(path.read_text(encoding="utf-8"))
        if option not in known
    }

    assert not unknown
