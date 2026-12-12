"""``muscari eval-sae``: settings from the SAE, other data, and the size of the evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from support_cli import read_json, train_arguments
from tiny import make_rows, write_jsonl

from muscari.cli import main
from muscari.cli.sae_metrics import default_eval_tokens


def test_evaluation_takes_encoder_settings_from_the_sae(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()

    report = tmp_path / "eval.json"
    main(
        [
            "eval-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(data_file)),
            *("--eval-tokens", "1000"),
            *("--text-batch-size", "8"),
            *("--device", "cpu"),
            *("--out", str(report)),
        ]
    )

    evaluated = read_json(report)
    trained = read_json(out / "metrics.json")
    assert evaluated["part"] == "holdout" and evaluated["holdout_pct"] == 10
    # Same held-out texts, same prompts, same truncation as the evaluation after training.
    assert evaluated["fvu"] == pytest.approx(trained["fvu"], rel=1e-5)
    assert evaluated["l0"] == pytest.approx(trained["l0"])
    assert json.loads(capsys.readouterr().out) == evaluated


def test_evaluation_reads_an_export_whose_labels_are_null(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    config = read_json(out / "sae_config.json")
    config["labels"] = None
    (out / "sae_config.json").write_text(json.dumps(config), encoding="utf-8")
    capsys.readouterr()

    main(
        [
            "eval-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(data_file)),
            *("--eval-tokens", "1000"),
            *("--text-batch-size", "8"),
            *("--device", "cpu"),
        ]
    )

    assert json.loads(capsys.readouterr().out)["part"] == "holdout"


def test_other_data_is_evaluated_in_full_by_default(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()
    other = write_jsonl(tmp_path / "other.jsonl", make_rows(100, seed=7))

    main(
        [
            "eval-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(other)),
            *("--eval-tokens", "500"),
            *("--device", "cpu"),
        ]
    )

    # The SAE records a 10% holdout, but none of these texts were seen in training.
    assert json.loads(capsys.readouterr().out)["part"] == "all"


def test_saelens_metrics_have_no_sae_timing(tiny_model_dir: Path, data_file: Path, tmp_path: Path) -> None:
    pytest.importorskip("sae_lens")
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out, trainer="saelens"))

    metrics = read_json(out / "metrics.json")
    assert metrics["sae_seconds"] is None and metrics["encoder_seconds"] > 0
    assert 0.0 <= metrics["train_unused_frac"] <= 1.0


def test_default_evaluation_size_grows_with_the_dictionary() -> None:
    assert default_eval_tokens(8_192) == 262_144
    assert default_eval_tokens(1_024) == 200_000
    assert default_eval_tokens(65_536) == 2_097_152


def test_evaluation_part_can_be_overridden(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()

    main(
        [
            "eval-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(data_file)),
            *("--holdout-part", "all"),
            *("--eval-tokens", "500"),
            *("--device", "cpu"),
        ]
    )

    assert json.loads(capsys.readouterr().out)["part"] == "all"
