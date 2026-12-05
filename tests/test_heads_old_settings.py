"""Heads saved by muscari 0.1 load after their settings were renamed after Sentence Transformers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")
from muscari.heads import SAEPooling, VocabularyPooling  # noqa: E402


def _rename_saved(directory: Path, renames: dict[str, str]) -> None:
    """Write the head's config as muscari 0.1 did, with the old names of the settings."""
    path = directory / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    for new, old in renames.items():
        config[old] = config.pop(new)
    path.write_text(json.dumps(config), encoding="utf-8")


def test_an_sae_head_with_token_chunk_loads(tmp_path):
    head = SAEPooling(8, 32, k=3, special_token_ids=[0], chunk_size=5)
    head.save(str(tmp_path))
    _rename_saved(tmp_path, {"chunk_size": "token_chunk"})

    loaded = SAEPooling.load(str(tmp_path))
    assert loaded.chunk_size == 5
    assert "token_chunk" not in json.dumps(loaded.get_config_dict())


@pytest.mark.parametrize(("saturate", "saturation"), [(True, "log1p"), (False, "none")])
def test_a_vocabulary_head_with_vocabulary_size_and_saturate_loads(tmp_path, saturate, saturation):
    head = VocabularyPooling(40, shift=1.0, fan_out=4, special_token_ids=[0], saturation=saturation)
    head.save(str(tmp_path))
    path = tmp_path / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["vocabulary_size"] = config.pop("embedding_dimension")
    config["saturate"] = config.pop("saturation") == "log1p"
    assert config["saturate"] is saturate
    path.write_text(json.dumps(config), encoding="utf-8")

    loaded = VocabularyPooling.load(str(tmp_path))
    assert (loaded.embedding_dimension, loaded.saturation, loaded.fan_out) == (40, saturation, 4)


def test_a_saturation_that_is_not_a_known_name_is_refused():
    with pytest.raises(ValueError, match="saturation must be one of"):
        VocabularyPooling(40, saturation="log")
