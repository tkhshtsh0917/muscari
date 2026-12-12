"""Retriever evaluation: loading saved models and the command on a saved model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT

from muscari import TopKSAE, save_topk_sae

pytest.importorskip("sentence_transformers")

from muscari.evaluation import models  # noqa: E402


def test_saved_project_models_load_without_remote_code(
    sparse_eval: SimpleNamespace, tiny_model_dir: Path, tmp_path: Path
) -> None:
    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    model = build_sparse_encoder(
        sae_dir, str(tiny_model_dir), prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}
    )
    model.save(str(tmp_path / "model"))
    assert not sparse_eval.needs_remote_code(str(tmp_path / "model"))
    assert sparse_eval.needs_remote_code("someone/published-model")

    modules = json.loads((tmp_path / "model" / "modules.json").read_text(encoding="utf-8"))
    modules[1]["type"] = "custom_code.Pooling"
    (tmp_path / "model" / "modules.json").write_text(json.dumps(modules), encoding="utf-8")
    assert sparse_eval.needs_remote_code(str(tmp_path / "model"))
    with pytest.raises(ValueError, match="trust_remote_code"):
        models.load_model(str(tmp_path / "model"), device="cpu")


def test_a_saved_model_cannot_switch_remote_code_on(
    tiny_model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading without the flag keeps it off for the tokenizer, whatever the files of the model name."""
    from transformers.models.auto import tokenization_auto

    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    build_sparse_encoder(sae_dir, str(tiny_model_dir), device="cpu").save(str(tmp_path / "model"))

    for config_file in (tmp_path / "model").rglob("tokenizer_config.json"):
        config = json.loads(config_file.read_text(encoding="utf-8"))
        config["auto_map"] = {"AutoTokenizer": [None, "someone/repository--tokenization.Tokenizer"]}
        config_file.write_text(json.dumps(config), encoding="utf-8")

    asked: list[object] = []

    def refuse(reference: object, *args: object, **kwargs: object) -> None:
        asked.append(reference)
        raise OSError("no code is fetched in this test")

    monkeypatch.setattr(tokenization_auto, "get_class_from_dynamic_module", refuse)
    loaded = models.load_model(str(tmp_path / "model"), device="cpu")
    assert loaded.trust_remote_code is False and asked == []

    # With the flag the same files do ask for the code, so the check above is not vacuous.
    with pytest.raises((OSError, ValueError)):
        models.load_model(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert asked == ["someone/repository--tokenization.Tokenizer"]


def test_only_module_classes_of_this_project_are_handed_over(tiny_model_dir: Path, tmp_path: Path) -> None:
    torch.manual_seed(42)
    from muscari.heads import SAEPooling, build_sparse_encoder

    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    build_sparse_encoder(sae_dir, str(tiny_model_dir), device="cpu").save(str(tmp_path / "model"))
    assert set(models.own_module_classes(str(tmp_path / "model")).values()) == {SAEPooling}
    assert models.own_module_classes("someone/published-model") == {}

    modules = json.loads((tmp_path / "model" / "modules.json").read_text(encoding="utf-8"))
    for name, message in (
        ("muscari.heads.build_sparse_encoder", "not a module class of this project"),
        ("muscari.heads.routes.Router", "not a module class of this project"),  # of Sentence Transformers
        ("muscari.sae.model.TopKSAE", "not a module class of this project"),  # not a module of a model
        ("muscari.gone.Head", "provide"),
    ):
        modules[1]["type"] = name
        (tmp_path / "model" / "modules.json").write_text(json.dumps(modules), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            models.own_module_classes(str(tmp_path / "model"))


def test_a_project_model_on_the_hub_loads_without_remote_code(
    tiny_model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Hub id is downloaded and then loaded as a directory, with the flag off and the installed classes."""
    import huggingface_hub

    from muscari.heads import SAEPooling, build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    build_sparse_encoder(sae_dir, str(tiny_model_dir), device="cpu").save(str(tmp_path / "model"))
    fetched: list[str] = []

    def download(repo_id: str, **kwargs: object) -> str:
        fetched.append(repo_id)
        return str(tmp_path / "model")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    loaded = models.load_model("someone/muscari-model", device="cpu")
    assert fetched == ["someone/muscari-model"]
    assert loaded.trust_remote_code is False
    assert any(isinstance(module, SAEPooling) for module in loaded.modules())

    # A directory is used as it is, and a name that is no repository id is left to Sentence Transformers.
    assert models.local_copy(str(tmp_path / "model")) == str(tmp_path / "model")
    assert models.local_copy("not/a/repository") == "not/a/repository"
    assert fetched == ["someone/muscari-model"]


def test_the_script_evaluates_a_saved_model(
    sparse_eval: SimpleNamespace, tiny_model_dir: Path, reranking_file: Path, retrieval_dir: Path, tmp_path: Path
) -> None:
    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    build_sparse_encoder(
        sae_dir, str(tiny_model_dir), prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}, max_seq_length=32
    ).save(str(tmp_path / "model"))
    out = tmp_path / "eval" / "result.json"
    common = [*("--device", "cpu"), *("--data-files", str(reranking_file)), *("--group-column", "q_id")]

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


def test_an_empty_prompt_removes_the_models_prompt_and_none_keeps_it(tiny_model_dir: Path, tmp_path: Path) -> None:
    from muscari.heads import build_sparse_encoder

    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 48, 4), {"max_seq_length": 32})
    prompts = {"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}
    build_sparse_encoder(sae_dir, str(tiny_model_dir), prompts=prompts, device="cpu").save(str(tmp_path / "model"))

    loaded = models.load_model(str(tmp_path / "model"), prompts={"query": "", "document": None}, device="cpu")
    assert loaded.prompts.get("query", "") == "" and loaded.prompts["document"] == DOCUMENT_PROMPT

    text = ["名古屋の名物料理は？"]
    without_prompt = loaded.encode(text, convert_to_tensor=True).to_dense()
    assert torch.equal(loaded.encode_query(text, convert_to_tensor=True).to_dense(), without_prompt)
    assert not torch.equal(loaded.encode_document(text, convert_to_tensor=True).to_dense(), without_prompt)
