"""The offline example must keep working with both trainers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "train_tiny.py"


@pytest.fixture(scope="module")
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("muscari_train_tiny_example", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("trainer", ["topk", "saelens"])
def test_example_trains_exports_and_evaluates(example: ModuleType, tmp_path: Path, trainer: str) -> None:
    if trainer == "saelens":
        pytest.importorskip("sae_lens")

    metrics = example.run(trainer, tmp_path, "cpu")
    config = json.loads((tmp_path / f"sae-{trainer}" / "sae_config.json").read_text(encoding="utf-8"))

    assert 0 < metrics["fvu"] < 1.5
    assert metrics["part"] == "holdout" and metrics["eval_tokens"] == 1000
    assert config["columns"]["query"] == example.QUERY_PROMPT
    assert config["trainer"].startswith(trainer)
