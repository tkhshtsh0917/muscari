"""Retriever evaluation: loading saved models and the command on a saved model."""

from __future__ import annotations

import json

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT

from muscari import TopKSAE, save_topk_sae

pytest.importorskip("sentence_transformers")


def test_saved_project_models_load_without_remote_code(sparse_eval, tiny_model_dir, tmp_path):
    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    model = build_sparse_encoder(
        sae_dir, str(tiny_model_dir), query_prompt=QUERY_PROMPT, document_prompt=DOCUMENT_PROMPT
    )
    model.save(str(tmp_path / "model"))
    assert not sparse_eval.needs_remote_code(str(tmp_path / "model"))
    assert sparse_eval.needs_remote_code("someone/published-model")

    modules = json.loads((tmp_path / "model" / "modules.json").read_text(encoding="utf-8"))
    modules[1]["type"] = "custom_code.Pooling"
    (tmp_path / "model" / "modules.json").write_text(json.dumps(modules), encoding="utf-8")
    assert sparse_eval.needs_remote_code(str(tmp_path / "model"))


def test_the_script_evaluates_a_saved_model(sparse_eval, tiny_model_dir, reranking_file, retrieval_dir, tmp_path):
    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    build_sparse_encoder(
        sae_dir, str(tiny_model_dir), query_prompt=QUERY_PROMPT, document_prompt=DOCUMENT_PROMPT, max_seq_length=32
    ).save(str(tmp_path / "model"))
    out = tmp_path / "eval" / "result.json"
    common = [*("--device", "cpu"), *("--files", str(reranking_file)), *("--group-column", "q_id")]

    saved = sparse_eval.run(
        sparse_eval.build_parser().parse_args(
            [
                *("--model", str(tmp_path / "model")),
                *common,
                *("--retrieval", str(retrieval_dir)),
                *("--caps", "full", "2/3"),
                *("--out", str(out)),
            ]
        )
    )
    untrained = sparse_eval.run(
        sparse_eval.build_parser().parse_args(
            [
                *("--sae", str(sae_dir)),
                *("--model", str(tiny_model_dir)),
                *("--query-prompt", QUERY_PROMPT),
                *("--document-prompt", DOCUMENT_PROMPT),
                *("--max-seq-length", "32"),
                *common,
                *("--out", str(tmp_path / "untrained.json")),
            ]
        )
    )

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["model"] == "model" and written["retrieval"]["corpus-set"]["caps"].keys() == {"full", "2/3"}
    assert written["reranking"]["titles"] is False and written["reranking"]["split"] == "test"
    assert saved["reranking"]["per_query"]["full"] == untrained["reranking"]["per_query"]["full"]
    with pytest.raises(SystemExit, match="Nothing to evaluate"):
        sparse_eval.run(sparse_eval.build_parser().parse_args(["--model", str(tmp_path / "model"), "--out", str(out)]))
