"""Importing an SAE with muscari's tensor layout must reproduce it exactly."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import load_file, save_file
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, load_sae, save_topk_sae
from muscari.cli import main

if TYPE_CHECKING:
    from muscari import ExportedSAE


@pytest.fixture(scope="module")
def importer() -> ModuleType:
    return importlib.import_module("muscari.sae.importing")


@pytest.fixture
def original(tmp_path: Path) -> ExportedSAE:
    torch.manual_seed(42)
    sae = TopKSAE(HIDDEN_SIZE, 64, 4)
    with torch.no_grad():
        sae.b_dec.normal_()
    return load_sae(save_topk_sae(tmp_path / "original", sae, {"max_seq_length": 32}))


def test_an_imported_sae_encodes_and_decodes_like_the_original(
    importer: ModuleType, original: ExportedSAE, tmp_path: Path
) -> None:
    weights = tmp_path / "model.safetensors"
    save_file(load_file(str(tmp_path / "original" / "sae.safetensors")), str(weights))

    main(
        [
            "import-sae",
            *("--weights", str(weights)),
            *("--k", "4"),
            *("--model", "some/encoder"),
            *("--max-seq-length", "32"),
            *("--columns", "anc:query=検索クエリ: ", "pos:document=検索文書: "),
            *("--out-dir", str(tmp_path / "imported")),
        ]
    )
    imported = load_sae(tmp_path / "imported")

    states = torch.randn(10, HIDDEN_SIZE)
    assert torch.equal(imported.encode(states), original.encode(states))
    assert torch.equal(imported(states), original(states))
    assert imported.config["columns"] == {"anc": "検索クエリ: ", "pos": "検索文書: "}
    assert imported.config["labels"] == {"anc": "query", "pos": "document"}
    assert imported.config["imported_from"] == "model.safetensors" and imported.config["base_model"] == "some/encoder"


def test_a_raw_encoder_bias_is_folded_on_request(importer: ModuleType, original: ExportedSAE, tmp_path: Path) -> None:
    tensors = load_file(str(tmp_path / "original" / "sae.safetensors"))
    tensors["encoder.bias"] = tensors["encoder.bias"] + tensors["encoder.weight"] @ tensors["decoder.bias"]
    save_file(tensors, str(tmp_path / "raw.safetensors"))

    out = importer.import_sae(
        tmp_path / "raw.safetensors",
        tmp_path / "folded",
        k=4,
        base_model="m",
        max_seq_length=32,
        fold_decoder_bias=True,
    )

    assert torch.allclose(load_sae(out).encoder_bias, original.encoder_bias, atol=1e-5)


def test_missing_tensors_and_bad_k_are_rejected(importer: ModuleType, original: ExportedSAE, tmp_path: Path) -> None:
    tensors = load_file(str(tmp_path / "original" / "sae.safetensors"))
    save_file({"W_enc": tensors["encoder.weight"]}, str(tmp_path / "other.safetensors"))
    with pytest.raises(ValueError, match="encoder.bias"):
        importer.import_sae(tmp_path / "other.safetensors", tmp_path / "x", k=4, base_model="m", max_seq_length=8)
    with pytest.raises(ValueError, match="k must be"):
        importer.import_sae(
            tmp_path / "original" / "sae.safetensors", tmp_path / "y", k=65, base_model="m", max_seq_length=8
        )


def test_an_sae_of_unit_length_inputs_is_recorded_as_one(
    importer: ModuleType, original: ExportedSAE, tmp_path: Path
) -> None:
    out = importer.import_sae(
        tmp_path / "original" / "sae.safetensors",
        tmp_path / "out",
        k=3,
        base_model="some/encoder",
        max_seq_length=64,
        normalize_inputs=True,
    )
    sae = load_sae(out)
    x = torch.randn(5, sae.d_in)

    assert sae.normalize_inputs
    assert torch.allclose(sae.encode(4.0 * x), sae.encode(x), atol=1e-6)


def test_a_qwen_scope_file_is_read_by_its_own_names_and_layer(
    importer: ModuleType, original: ExportedSAE, tmp_path: Path
) -> None:
    ours = load_file(str(tmp_path / "original" / "sae.safetensors"))
    theirs = {
        "W_enc": ours["encoder.weight"],
        "b_enc": ours["encoder.bias"],
        "W_dec": ours["decoder.weight"],
        "b_dec": ours["decoder.bias"],
    }
    torch.save(theirs, tmp_path / "layer11.sae.pt")

    main(
        [
            "import-sae",
            *("--weights", str(tmp_path / "layer11.sae.pt"), "--layout", "qwen-scope", "--layer", "12"),
            *("--k", "4", "--model", "some/decoder", "--max-seq-length", "128", "--out-dir", str(tmp_path / "scope")),
        ]
    )
    imported = load_sae(tmp_path / "scope")

    states = torch.randn(10, HIDDEN_SIZE)
    assert torch.equal(imported.encode(states), original.encode(states))
    assert imported.config["layer"] == 12 and imported.config["imported_from"] == "layer11.sae.pt"
    with pytest.raises(ValueError, match="layout"):
        importer.import_sae(
            tmp_path / "layer11.sae.pt", tmp_path / "x", k=4, base_model="m", max_seq_length=8, layout="other"
        )
    with pytest.raises(ValueError, match="has no"):
        importer.import_sae(tmp_path / "layer11.sae.pt", tmp_path / "x", k=4, base_model="m", max_seq_length=8)


def test_a_pickle_with_anything_but_tensors_is_refused(importer: ModuleType, tmp_path: Path) -> None:
    import pickle

    class Payload:
        def __reduce__(self) -> tuple[Callable[..., object], tuple[str]]:
            return (print, ("ran",))

    with open(tmp_path / "bad.pt", "wb") as handle:
        pickle.dump({"W_enc": Payload()}, handle)

    with pytest.raises(pickle.UnpicklingError):
        importer.import_sae(
            tmp_path / "bad.pt", tmp_path / "x", k=4, base_model="m", max_seq_length=8, layout="qwen-scope"
        )
