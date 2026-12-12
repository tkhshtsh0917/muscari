"""``muscari inspect-sae``, statistics by kind of text, and the masked-LM loss recovered."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from support_cli import read_json, train_arguments
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, WORDS

from muscari.cli import main


def test_inspection_lists_latents_with_readable_tokens(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()

    main(
        [
            "inspect-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(data_file)),
            *("--eval-tokens", "1000"),
            *("--top-tokens", "3"),
            *("--show", "5"),
            *("--device", "cpu"),
        ]
    )
    captured = capsys.readouterr()

    records = [json.loads(line) for line in (out / "latents.jsonl").read_text(encoding="utf-8").splitlines()]
    frequencies = [record["frequency"] for record in records]
    assert len(records) == 128 and frequencies == sorted(frequencies, reverse=True)
    assert sum(frequencies) == pytest.approx(read_json(out / "metrics.json")["l0"], rel=0.2)
    assert all(len(record["top_tokens"]) <= 3 for record in records)
    assert all(entry["token"] in WORDS for entry in records[0]["top_tokens"])  # prompts are excluded
    assert len(captured.out.splitlines()) == 6  # a header and five latents
    assert "wrote 128 latents to latents.jsonl" in captured.err


def test_labels_split_the_statistics_of_an_encoder_without_prompts(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    arguments = train_arguments(tiny_model_dir, data_file, out)
    first = arguments.index("--columns") + 1
    arguments[first : first + 3] = ["anc:query=", "pos:document=", "neg:document="]
    main(arguments)
    capsys.readouterr()

    config = read_json(out / "sae_config.json")
    metrics = read_json(out / "metrics.json")
    assert config["columns"] == {"anc": "", "pos": "", "neg": ""}
    assert config["labels"] == {"anc": "query", "pos": "document", "neg": "document"}
    assert set(metrics["tokens_encoded_by_kind"]) == set(metrics["by_kind"]) == {"query", "document"}
    assert {frozenset(entry["kinds"]) for entry in metrics["text_level"]["flops"]} == {
        frozenset({"query"}),
        frozenset({"document"}),
        frozenset({"query", "document"}),
    }

    main(
        [
            "eval-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--data-files", str(data_file)),
            *("--eval-tokens", "500"),
            *("--device", "cpu"),
        ]
    )
    again = json.loads(capsys.readouterr().out)
    assert set(again["by_kind"]) == {"query", "document"}  # the labels come from the SAE config


def test_one_label_cannot_stand_for_two_prompts(tiny_model_dir: Path, data_file: Path, tmp_path: Path) -> None:
    arguments = train_arguments(tiny_model_dir, data_file, tmp_path / "run")
    first = arguments.index("--columns") + 1
    arguments[first : first + 3] = [f"anc:text={QUERY_PROMPT}", f"pos:text={DOCUMENT_PROMPT}"]

    with pytest.raises(SystemExit, match="different prompts"):
        main(arguments)


def test_evaluation_can_measure_the_masked_lm_loss_recovered(
    tiny_model_dir: Path, tiny_mlm_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_mlm_dir, data_file, out))
    capsys.readouterr()
    arguments = [
        "eval-sae",
        *("--sae", str(out)),
        *("--data-files", str(data_file)),
        *("--eval-tokens", "500"),
        *("--mlm-texts", "30"),
        *("--mlm-probability", "0.3"),
        *("--device", "cpu"),
    ]

    main([*arguments, *("--model", str(tiny_mlm_dir))])
    mlm = json.loads(capsys.readouterr().out)["mlm"]

    assert mlm["texts"] == 30 and mlm["mask_probability"] == 0.3 and mlm["masked_tokens"] > 0
    assert mlm["loss_clean"] > 0 and mlm["loss_mean"] > 0
    assert mlm["recovered"] == pytest.approx(
        (mlm["loss_mean"] - mlm["loss_spliced"]) / (mlm["loss_mean"] - mlm["loss_clean"])
    )

    with pytest.raises(SystemExit, match="no trained language-model head"):
        main([*arguments, *("--model", str(tiny_model_dir))])
