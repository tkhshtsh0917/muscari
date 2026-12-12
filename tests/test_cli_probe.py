"""``muscari probe-sae``: reranking with and without the SAE, prompts and the benchmark preset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from support_cli import read_json, train_arguments
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows, write_jsonl

from muscari.cli import main


def reranking_rows(
    n: int, *, query: str = "query", document: str = "text", label: str = "label"
) -> list[dict[str, Any]]:
    """Long-format rows: every query of ``make_rows`` with its positive and its two negatives."""
    return [
        {"q_id": f"q{index}", query: row["anc"], document: text, label: relevance, "title": "名古屋"}
        for index, row in enumerate(make_rows(n, seed=7))
        for text, relevance in ((row["neg"][0], 0), (row["pos"], 1), (row["neg"][1], 0))
    ]


def test_probe_reranks_with_and_without_the_sae(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()
    candidates = write_jsonl(tmp_path / "rerank.jsonl", reranking_rows(12))
    arguments = [
        "probe-sae",
        *("--sae", str(out)),
        *("--model", str(tiny_model_dir)),
        *("--data-files", str(candidates)),
        *("--query-prompt", QUERY_PROMPT),
        *("--document-prompt", DOCUMENT_PROMPT),
        *("--max-queries", "5"),
        *("--out", str(tmp_path / "probe.json")),
        *("--device", "cpu"),
    ]

    main(arguments)
    result = json.loads(capsys.readouterr().out)

    assert result == read_json(tmp_path / "probe.json")
    assert (result["queries"], result["candidates_per_query"], result["relevant_per_query"]) == (5, 3.0, 1.0)
    assert result["dataset"] == ["rerank.jsonl"] and result["query_prompt"] == QUERY_PROMPT
    assert set(result["dense"]) == {"original", "spliced", "empty", "recovered", "cosine"}
    assert set(result["sparse"]) == {
        "plain",
        "idf",
        "bm25",
        "sum_dot",
        "query_active_dims",
        "document_active_dims",
        "avg_flops",
        "masked_latents",
    }
    assert result["sparse"]["masked_latents"] == []
    assert 4 <= result["sparse"]["query_active_dims"] <= result["sparse"]["document_active_dims"]
    assert 0.5 < result["dense"]["cosine"]["document"]["mean"] <= 1.0

    main([*arguments[:-4], *("--max-queries", "0"), *("--device", "cpu")])
    assert json.loads(capsys.readouterr().out)["queries"] == 12

    main([*arguments, *("--masked-latents", "0", "1")])
    masked = json.loads(capsys.readouterr().out)
    assert [entry["latent"] for entry in masked["sparse"]["masked_latents"]] == [0, 1]
    assert masked["sparse"]["avg_flops"] <= result["sparse"]["avg_flops"] and masked["dense"] == result["dense"]


def test_probe_needs_the_prompts_of_an_sae_trained_with_prompts(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    candidates = write_jsonl(tmp_path / "rerank.jsonl", reranking_rows(3))

    with pytest.raises(SystemExit, match="--query-prompt"):
        main(["probe-sae", *("--sae", str(out)), *("--model", str(tiny_model_dir)), *("--data-files", str(candidates))])
    with pytest.raises(SystemExit, match="--benchmark, --dataset or --data-files"):
        main(["probe-sae", *("--sae", str(out)), *("--model", str(tiny_model_dir))])


def test_probe_benchmark_preset_names_the_dataset_and_its_columns(
    tiny_model_dir: Path,
    data_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))
    capsys.readouterr()
    seen: dict[str, Any] = {}

    def fake_load_rows(**kwargs: Any) -> list[dict[str, Any]]:
        seen.update(kwargs)
        return reranking_rows(4, query="question")

    monkeypatch.setattr("muscari.cli.probe_sae.load_rows", fake_load_rows)
    main(
        [
            "probe-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--benchmark", "jqara"),
            *("--query-prompt", QUERY_PROMPT),
            *("--document-prompt", DOCUMENT_PROMPT),
            *("--device", "cpu"),
        ]
    )
    result = json.loads(capsys.readouterr().out)

    assert (seen["dataset"], seen["split"]) == ("hotchpotch/JQaRA", "test")
    assert seen["column_names"] == ["question", "text", "label", "q_id", "title"]
    assert (result["dataset"], result["split"], result["queries"]) == ("hotchpotch/JQaRA", "test", 4)
    assert result["title_column"] == "title"  # documents are "{title} {text}", as in the JQaRA evaluator

    main(
        [
            "probe-sae",
            *("--sae", str(out)),
            *("--model", str(tiny_model_dir)),
            *("--benchmark", "jqara"),
            *("--split", "dev"),
            "--without-title",
            *("--query-prompt", QUERY_PROMPT),
            *("--document-prompt", DOCUMENT_PROMPT),
            *("--device", "cpu"),
        ]
    )
    untitled = json.loads(capsys.readouterr().out)
    assert seen["split"] == "dev" and seen["column_names"] == ["question", "text", "label", "q_id"]
    assert untitled["title_column"] is None and untitled["split"] == "dev"
