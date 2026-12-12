"""An option renamed in 0.2 is refused under its old name, not taken as an abbreviation of the new one."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

# Building the parser of every command and example imports the parts for retrieval, which the core
# install (the compatibility job without extras) does not have.
pytest.importorskip("sentence_transformers")


from muscari.cli.main import COMMANDS, overview_parser  # noqa: E402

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


def command_parser(name: str) -> argparse.ArgumentParser:
    module = importlib.import_module(f"muscari.cli.{COMMANDS[name].module}")
    return module.build_parser()


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_no_command_takes_abbreviated_options(name: str) -> None:
    assert command_parser(name).allow_abbrev is False


def test_the_old_column_option_of_import_sae_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    # Before 0.2 `--column` was repeated; taken as `--columns`, each one replaced the last.
    with pytest.raises(SystemExit):
        command_parser("import-sae").parse_args(
            [*IMPORT_SAE, "--out-dir", "o", "--column", "query", "--column", "text"]
        )

    assert "--column" in capsys.readouterr().err


def test_out_no_longer_names_a_directory(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        command_parser("import-sae").parse_args([*IMPORT_SAE, "--out", "o"])

    assert "--out" in capsys.readouterr().err


def test_the_new_names_still_parse() -> None:
    args = command_parser("import-sae").parse_args([*IMPORT_SAE, "--out-dir", "o", "--columns", "query", "text"])

    assert [column.name for column in args.columns] == ["query", "text"]
    assert args.out_dir == "o"


@pytest.mark.parametrize("name", EXAMPLE_SCRIPTS)
def test_no_example_script_takes_abbreviated_options(name: str) -> None:
    spec = importlib.util.spec_from_file_location(f"muscari_example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.build_parser().allow_abbrev is False


def test_the_retriever_recipe_refuses_out_for_its_directory(capsys: pytest.CaptureFixture[str]) -> None:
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
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parsers.append(module.build_parser())

    return {option for parser in parsers for action in parser._actions for option in action.option_strings}


def mentioned_options(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*[a-z0-9](?![a-z0-9-])", text))


def test_recipes_and_messages_name_only_options_that_exist() -> None:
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


def retriever_recipe_parser() -> argparse.ArgumentParser:
    sys.path.insert(0, str(EXAMPLES))
    try:
        from train_retriever.options import build_parser
    finally:
        sys.path.remove(str(EXAMPLES))

    return build_parser()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("--regularizer-warmup", "--regularizer-warmup-ratio"),
        ("--loss-scale-share", "--loss-scale-warmup-ratio"),
        ("--eval-chunk", "--eval-chunk-size"),
    ],
)
def test_the_retriever_recipe_refuses_its_renamed_options(
    capsys: pytest.CaptureFixture[str], old: str, new: str
) -> None:
    base = ["--head", "sae", "--model", "m", "--dataset", "d", "--out-dir", "o"]
    parser = retriever_recipe_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([*base, old, "0.5"])
    assert old in capsys.readouterr().err
    assert parser.parse_args([*base, new, "1"]) is not None


EVAL = ["--model", "m", "--benchmark", "jqara", "--out", "r.json"]


def test_eval_retriever_refuses_chunk(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        command_parser("eval-retriever").parse_args([*EVAL, "--chunk", "8"])

    assert "--chunk" in capsys.readouterr().err
    args = command_parser("eval-retriever").parse_args([*EVAL, "--chunk-size", "8"])
    assert args.chunk_size == 8


DOCS = Path(__file__).resolve().parents[1] / "docs"
# Pages that quote other versions on purpose: the move from 0.1 and the records of past runs.
QUOTING_PAGES = ("getting-started/upgrade.md", "about/changelog.md")


def documented_commands() -> list[tuple[str, str, str]]:
    """``(page, program, command line)`` for each command of muscari or of an example in the docs' shell blocks."""
    found = []
    for page in sorted(DOCS.rglob("*.md")):
        name = page.relative_to(DOCS).as_posix()
        if name.startswith("measurements/") or name in QUOTING_PAGES:
            continue

        for block in re.findall(r"```(?:bash|shell|sh)\n(.*?)```", page.read_text(encoding="utf-8"), flags=re.S):
            for line in block.replace("\\\n", " ").splitlines():
                match = re.match(r"\s*(?:muscari ([a-z-]+)|python (examples/[\w/]+?)(?:\.py)?)(?:\s|$)", line)
                program = match and (match.group(1) or match.group(2))
                if (
                    match
                    and program
                    and (match.group(1) or program == "examples/train_retriever" or program[9:] in EXAMPLE_SCRIPTS)
                ):
                    found.append((name, program, line))
    return found


def program_parser(program: str) -> argparse.ArgumentParser:
    if not program.startswith("examples/"):
        return command_parser(program)
    if program == "examples/train_retriever":
        return retriever_recipe_parser()

    spec = importlib.util.spec_from_file_location("muscari_example_doc", EXAMPLES / f"{program[9:]}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def test_every_documented_command_uses_options_of_its_own() -> None:
    # An option that exists in another command (``--out`` of eval-retriever) must not pass for train-sae.
    commands = documented_commands()
    unknown = []
    for page, program, line in commands:
        own = {option for action in program_parser(program)._actions for option in action.option_strings}
        unknown += [f"{page}: {program} {option}" for option in mentioned_options(line) if option not in own]

    assert len(commands) > 20 and not unknown
