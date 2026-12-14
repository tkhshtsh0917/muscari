"""The models published with muscari still load: their saved configs, read by the present code.

The files under ``tests/published`` are copies of what the Hugging Face Hub serves for the four published
models: as muscari 0.1 wrote them, and, for the two retrievers, the head configs saved again with the names
of 0.2 (the folders ending in ``-0.2``). The weights are left out; the head configs, the module paths and
the SAE configs are what a rename could break.
"""

from __future__ import annotations

import importlib
import inspect
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")
from muscari.heads import SAEPooling, VocabularyPooling  # noqa: E402
from muscari.sae.format import read_config  # noqa: E402

PUBLISHED = Path(__file__).parent / "published"
RETRIEVERS = {"muscari-ja-310m-sae": "1_SAEPooling", "muscari-ja-310m-vocab": "1_VocabularyPooling"}


SAVED_BY = ("", "-0.2")  # the folder suffix of the configs muscari 0.1 wrote, and of those saved again with 0.2


def _head_folder(model: str, saved_by: str, tmp_path: Path) -> Path:
    """The saved head of ``model`` in a folder of its own, as Sentence Transformers hands it to ``load``."""
    folder = tmp_path / RETRIEVERS[model]
    shutil.copytree(PUBLISHED / f"{model}{saved_by}" / RETRIEVERS[model], folder)
    return folder


@pytest.mark.parametrize("model", sorted(RETRIEVERS))
def test_every_module_path_of_a_published_retriever_still_names_a_class(model: str) -> None:
    for module in json.loads((PUBLISHED / model / "modules.json").read_text(encoding="utf-8")):
        path, name = module["type"].rsplit(".", 1)
        assert inspect.isclass(getattr(importlib.import_module(path), name)), module["type"]


@pytest.mark.parametrize("saved_by", SAVED_BY)
def test_the_published_vocabulary_head_loads(saved_by: str, tmp_path: Path) -> None:
    head = VocabularyPooling.load(str(_head_folder("muscari-ja-310m-vocab", saved_by, tmp_path)))

    assert (head.embedding_dimension, head.fan_out, head.saturation) == (102400, 16, "log1p")
    assert head.shift == pytest.approx(8.312881469726562) and head.special_token_ids == [1, 2, 3, 4, 6]


@pytest.mark.parametrize("saved_by", SAVED_BY)
def test_the_published_sae_head_config_fits_the_constructor(saved_by: str, tmp_path: Path) -> None:
    # Building the head would allocate the 65,536 x 768 encoder only for it to be overwritten by the
    # weights; binding the config to the constructor's signature is the part a rename can break.
    config = SAEPooling.load_config(str(_head_folder("muscari-ja-310m-sae", saved_by, tmp_path)))
    bound = inspect.signature(SAEPooling).bind(**config).arguments

    assert (bound["d_in"], bound["num_latents"], bound["k"], bound["chunk_size"]) == (768, 65536, 16, 4096)
    assert bound["saturation"] == "log1p" and len(bound["masked_latents"]) == 27 and not bound["trainable"]


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("ruri-v3-pt-310m-sae-65k", "cl-nagoya/ruri-v3-pt-310m"),
        ("modernbert-ja-310m-sae-65k", "sbintuitions/modernbert-ja-310m"),
    ],
)
def test_a_published_sae_config_is_read(model: str, base_model: str) -> None:
    config = read_config(PUBLISHED / model)

    assert (config["base_model"], config["d_in"], config["num_latents"], config["k"]) == (base_model, 768, 65536, 16)
    assert (config["layer"], config["include_prompt"], config["max_seq_length"]) == ("last_hidden_state", False, 1024)
