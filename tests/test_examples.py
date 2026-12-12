"""The short examples run end to end on the tiny random encoders, offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows, perfect_sae, write_jsonl

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
QUERY = "名古屋 求人"
DOCUMENTS = ["名古屋 求人 営業 正社員", "東京 経理 派遣 在宅"]


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"muscari_example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_sae_on_its_own_shows_tokens_and_ranks_texts(
    tiny_model_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    perfect_sae(tmp_path / "sae")
    load("use_sae").main(
        [
            *("--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir)),
            *("--query", QUERY, "--documents", *DOCUMENTS),
            *("--query-prompt", QUERY_PROMPT, "--document-prompt", DOCUMENT_PROMPT),
            *("--device", "cpu"),
        ]
    )
    printed = capsys.readouterr().out

    assert "reconstruction FVU 0.000" in printed  # the SAE reconstructs exactly
    assert "名古屋" in printed and "shared latents" in printed
    assert "名古屋 ↔ 名古屋" in printed  # the shared latents are listed with the tokens behind them


@pytest.fixture
def pairs(tmp_path: Path) -> Path:
    return write_jsonl(tmp_path / "pairs.jsonl", make_rows(32))


def test_an_sae_head_trains_and_the_saved_model_searches(
    tiny_model_dir: Path, pairs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("accelerate")
    perfect_sae(tmp_path / "sae")

    load("train_sae_head").main(
        [
            *("--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir)),
            *("--data-files", str(pairs), "--query-column", "anc", "--positive-column", "pos"),
            *("--query-prompt", QUERY_PROMPT, "--document-prompt", DOCUMENT_PROMPT),
            *("--max-steps", "2", "--batch-size", "4", "--max-seq-length", "32", "--device", "cpu"),
            *("--out-dir", str(tmp_path / "run")),
        ]
    )
    load("use_retriever").main(
        ["--model", str(tmp_path / "run" / "model"), "--queries", QUERY, "--documents", *DOCUMENTS, "--device", "cpu"]
    )
    printed = capsys.readouterr().out

    assert "query terms: #" in printed  # SAE latents are shown by their ids
    assert all(document in printed for document in DOCUMENTS)


def test_a_vocabulary_head_trains_with_an_estimated_shift(
    tiny_mlm_dir: Path, pairs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("accelerate")

    load("train_vocabulary_head").main(
        [
            *("--model", str(tiny_mlm_dir), "--fan-out", "4"),
            *("--data-files", str(pairs), "--query-column", "anc", "--positive-column", "pos"),
            *("--max-steps", "2", "--batch-size", "4", "--max-seq-length", "32", "--device", "cpu"),
            *("--out-dir", str(tmp_path / "run")),
        ]
    )
    load("use_retriever").main(
        ["--model", str(tmp_path / "run" / "model"), "--queries", QUERY, "--documents", *DOCUMENTS, "--device", "cpu"]
    )
    printed = capsys.readouterr().out

    assert "shift" in printed and "fan-out 4" in printed
    assert "query terms:" in printed and "#" not in printed.split("query terms:")[1].split("\n")[0]


def test_an_untrained_sae_head_searches_without_training(
    tiny_model_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sentence_transformers")
    perfect_sae(tmp_path / "sae")

    load("use_retriever").main(
        [
            *("--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir)),
            *("--queries", QUERY, "--documents", *DOCUMENTS, "--device", "cpu"),
        ]
    )

    assert "1." in capsys.readouterr().out


def test_a_search_engine_returns_the_models_own_ranking(
    tiny_model_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    perfect_sae(tmp_path / "sae")
    passages = tmp_path / "passages.txt"
    passages.write_text("\n".join([*DOCUMENTS, "", "名古屋 開発 正社員"]) + "\n", encoding="utf-8")

    load("search_engine").main(
        [
            *("--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir), "--device", "cpu"),
            *("--queries", QUERY, "--documents-file", str(passages)),
            *("--query-cap", "8", "--document-cap", "16", "--top", "2", "--path", str(tmp_path / "index")),
        ]
    )
    printed = capsys.readouterr().out

    assert "3 documents indexed, 16 weights each" in printed
    assert "(8 weights; the engine's ranking is the exact one: True)" in printed
    assert "  2. " in printed and "  3. " not in printed


def test_an_existing_collection_is_kept_unless_replacing_is_asked_for(
    tiny_model_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    perfect_sae(tmp_path / "sae")
    arguments = [
        *("--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir), "--device", "cpu"),
        *("--queries", QUERY, "--documents", *DOCUMENTS, "--path", str(tmp_path / "index")),
    ]
    search_engine = load("search_engine")
    search_engine.main(arguments)

    with pytest.raises(SystemExit, match="exists already"):
        search_engine.main(arguments)

    search_engine.main([*arguments, "--replace"])
    assert capsys.readouterr().out.count("2 documents indexed") == 2
