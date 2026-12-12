"""How the commands read data and arguments, and how they are reached."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from support_cli import read_json, train_arguments
from tiny import DOCUMENT_PROMPT, make_rows

from muscari.cli import main
from muscari.data import load_rows


def test_plain_text_files_provide_a_text_column(tiny_model_dir: Path, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(str(row["pos"]) for row in make_rows(400)) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    arguments = train_arguments(tiny_model_dir, corpus, out)
    start = arguments.index("--columns")
    arguments[start + 1 : start + 4] = [f"text={DOCUMENT_PROMPT}"]

    main(arguments)

    assert read_json(out / "sae_config.json")["columns"] == {"text": DOCUMENT_PROMPT}


def test_rows_are_shuffled_reproducibly_and_keep_only_wanted_columns(data_file: Path) -> None:
    def load(seed: int) -> list[dict]:
        rows = load_rows(
            dataset=None,
            subsets=None,
            data_files=[str(data_file)],
            split="train",
            column_names=["anc", "pos"],
            seed=seed,
        )
        return list(rows)

    original = [row["anc"] for row in make_rows(300)]
    first = load(0)

    assert set(first[0]) == {"anc", "pos"}
    assert [row["anc"] for row in first] != original
    assert sorted(row["anc"] for row in first) == sorted(original)
    assert first == load(0)
    assert first != load(1)


def test_unusable_data_files_are_rejected(data_file: Path, tmp_path: Path) -> None:
    arguments: dict[str, Any] = {"dataset": None, "subsets": None, "split": "train", "seed": 0}

    with pytest.raises(ValueError, match="one extension"):
        load_rows(data_files=["rows.tsv"], column_names=["anc"], **arguments)
    with pytest.raises(ValueError, match="one extension"):
        load_rows(data_files=["rows.jsonl", "rows.csv"], column_names=["anc"], **arguments)
    with pytest.raises(ValueError, match="None of the columns"):
        load_rows(data_files=[str(data_file)], column_names=["missing"], **arguments)


def test_missing_required_arguments_exit_with_usage(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["train-sae", "--trainer", "topk", "--out-dir", "x"])

    assert "--model" in capsys.readouterr().err


def test_commands_with_their_own_modules_are_reached_through_the_one_entry_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``compare-runs`` and the other delegated commands parse their own options."""
    from muscari.cli import COMMANDS, main

    def result(values: dict[str, float]) -> dict[str, Any]:
        return {"reranking": {"per_query": {"full": {query: {"ndcg@10": value} for query, value in values.items()}}}}

    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps(result({"q1": 0.2, "q2": 0.4, "q3": 0.6})), encoding="utf-8")
    second.write_text(json.dumps(result({"q1": 0.3, "q2": 0.5, "q3": 0.7})), encoding="utf-8")

    main(["compare-runs", "--a", str(first), "--b", str(second), "--resamples", "200"])

    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["difference"] == pytest.approx(0.1) and printed["queries"] == 3
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in COMMANDS)
