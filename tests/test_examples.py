"""The short examples run end to end on the tiny random encoders, offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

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


class FakeEngine:
    """The calls ``search_lucene.py`` makes, answered from memory: dot products of the stored and the asked weights."""

    def __init__(self) -> None:
        self.indexes: dict[str, dict[str, dict[str, float]]] = {}
        self.indices = SimpleNamespace(
            exists=lambda index: index in self.indexes,
            create=lambda index, body: self.indexes.update({index: {}}),
            delete=lambda index: self.indexes.pop(index),
            refresh=lambda index: None,
        )
        self.asked: list[dict[str, Any]] = []

    def bulk(self, client: FakeEngine, actions: Any) -> None:
        for action in actions:
            self.indexes[action["_index"]][action["_id"]] = action["sparse"]

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        self.asked.append(body["query"])
        ((kind, clause),) = body["query"].items()
        weights = clause["sparse"]["query_tokens"] if kind == "neural_sparse" else clause["query_vector"]
        scores = {
            key: sum(weight * row.get(name, 0.0) for name, weight in weights.items())
            for key, row in self.indexes[index].items()
        }
        best = sorted(scores, key=lambda key: -scores[key])[: body["size"]]
        return {"hits": {"hits": [{"_id": key, "_score": scores[key]} for key in best]}}

    def close(self) -> None:
        pass


@pytest.mark.parametrize("engine", ["opensearch", "elasticsearch"])
def test_the_lucene_engines_are_asked_for_the_dot_product(
    engine: str,
    tiny_model_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sentence_transformers")
    perfect_sae(tmp_path / "sae")
    passages = tmp_path / "passages.txt"
    passages.write_text("\n".join([*DOCUMENTS, "", "名古屋 開発 正社員"]) + "\n", encoding="utf-8")
    script, server = load("search_lucene"), FakeEngine()
    monkeypatch.setattr(script, "connect", lambda engine, url: (server, server))
    arguments = [
        *("--engine", engine, "--sae", str(tmp_path / "sae"), "--model", str(tiny_model_dir), "--device", "cpu"),
        *("--queries", QUERY, "--documents-file", str(passages), "--query-cap", "8", "--top", "3"),
    ]

    script.main(arguments)
    lines = [line for line in capsys.readouterr().out.splitlines() if "(exact" in line]
    assert len(lines) == 3
    for line in lines:  # the engine's score is the exact one
        assert line.split()[1] == line.split("(exact")[1].split(")")[0].strip()

    if engine == "elasticsearch":
        assert server.asked[0]["sparse_vector"]["prune"] is False
        assert script.FIELD_TYPES[engine]["index_options"] == {"prune": False}

    with pytest.raises(SystemExit, match="exists already"):
        script.main(arguments)
    script.main([*arguments, "--replace"])
    assert [len(rows) for rows in server.indexes.values()] == [3]
