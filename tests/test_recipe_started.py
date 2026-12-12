"""``options.json`` of the retrieval example: what stops a second start, and what it keeps of the first."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import arguments

VOCAB = ("vocab", "--max-steps", "4")


def run(example: ModuleType, model: Path, data: tuple[Path, Path], out: Path, *extra: str) -> dict[str, Any]:
    head, *options = VOCAB
    return example.run(arguments(example, head, model, data, out, *options, *extra))


def test_a_start_that_fails_on_its_data_does_not_block_the_folder(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    missing = (tmp_path / "typo.jsonl", data[1])
    with pytest.raises(FileNotFoundError):
        run(example, tiny_mlm_dir, missing, out)
    assert not (out / "options.json").exists()

    assert "after" in run(example, tiny_mlm_dir, data, out)


def test_the_record_holds_names_not_directories_and_survives_a_move(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    first = run(example, tiny_mlm_dir, data, out)
    recorded = (out / "options.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in recorded and str(tiny_mlm_dir.parent) not in recorded
    assert json.loads(recorded)["model"] == tiny_mlm_dir.name

    # The same encoder and data under other directories, as on another machine, continue the run.
    moved_model = shutil.copytree(tiny_mlm_dir, tmp_path / "elsewhere" / tiny_mlm_dir.name)
    train, rerank = (Path(shutil.copy(file, tmp_path / "elsewhere" / file.name)) for file in data)
    moved_data = (train, rerank)
    (out / "results.json").unlink()
    again = run(example, moved_model, moved_data, out, "--mini-batch-size", "2")
    assert again["resumed"] and again["before"] == first["before"]


def test_another_seed_stops_and_says_how_to_go_on(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    run(example, tiny_mlm_dir, data, out)

    with pytest.raises(SystemExit, match=r"seed: 42 -> 7\)\. Use another --out-dir, or delete options\.json"):
        run(example, tiny_mlm_dir, data, out, "--seed", "7")

    # An option the first start did not know of is not held against the second.
    record = json.loads((out / "options.json").read_text(encoding="utf-8"))
    del record["fan_out"]
    (out / "options.json").write_text(json.dumps(record), encoding="utf-8")
    (out / "results.json").unlink()
    assert run(example, tiny_mlm_dir, data, out)["resumed"]


def test_a_run_without_a_record_continues_with_a_warning(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    run(example, tiny_mlm_dir, data, out)
    (out / "options.json").unlink()
    (out / "results.json").unlink()

    with pytest.warns(UserWarning, match="without options.json"):
        assert run(example, tiny_mlm_dir, data, out, "--seed", "7")["resumed"]
