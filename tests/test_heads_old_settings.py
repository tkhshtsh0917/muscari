"""Heads saved by earlier releases load: settings renamed after Sentence Transformers in 0.2, and removed in 1.2."""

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


def test_an_sae_head_with_token_chunk_loads(tmp_path: Path) -> None:
    head = SAEPooling(8, 32, k=3, special_token_ids=[0], chunk_size=5)
    head.save(str(tmp_path))
    _rename_saved(tmp_path, {"chunk_size": "token_chunk"})

    loaded = SAEPooling.load(str(tmp_path))
    assert loaded.chunk_size == 5
    assert "token_chunk" not in json.dumps(loaded.get_config_dict())


@pytest.mark.parametrize(("saturate", "saturation"), [(True, "log1p"), (False, "none")])
def test_a_vocabulary_head_with_vocabulary_size_and_saturate_loads(
    tmp_path: Path, saturate: bool, saturation: str
) -> None:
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


def test_a_saturation_that_is_not_a_known_name_is_refused() -> None:
    with pytest.raises(ValueError, match="saturation must be one of"):
        VocabularyPooling(40, saturation="log")


def _saved_config(head: SAEPooling | VocabularyPooling, directory: Path, extra: dict[str, object]) -> None:
    """Save ``head`` and add ``extra`` to its config, as an edited or half-converted file would."""
    directory.mkdir(parents=True, exist_ok=True)
    head.save(str(directory))
    path = directory / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(config | extra), encoding="utf-8")


def test_an_old_and_a_new_name_that_agree_load(tmp_path: Path) -> None:
    _saved_config(SAEPooling(8, 32, k=3, chunk_size=5), tmp_path / "sae", {"token_chunk": 5})
    _saved_config(VocabularyPooling(40, shift=1.0, saturation="none"), tmp_path / "vocab", {"saturate": False})

    assert SAEPooling.load(str(tmp_path / "sae")).chunk_size == 5
    assert VocabularyPooling.load(str(tmp_path / "vocab")).saturation == "none"


@pytest.mark.parametrize(
    ("head", "extra", "old"),
    [
        (SAEPooling(8, 32, k=3, chunk_size=5), {"token_chunk": 6}, "token_chunk"),
        (VocabularyPooling(40, shift=1.0), {"vocabulary_size": 41}, "vocabulary_size"),
        (VocabularyPooling(40, shift=1.0, saturation="log1p"), {"saturate": False}, "saturate"),
    ],
)
def test_an_old_and_a_new_name_that_disagree_are_refused_by_name(
    tmp_path: Path, head: SAEPooling | VocabularyPooling, extra: dict[str, object], old: str
) -> None:
    _saved_config(head, tmp_path, extra)

    with pytest.raises(ValueError, match=old):
        type(head).load(str(tmp_path))


UNUSED: dict[str, object] = {
    "probability_threshold": None,
    "temperature": 1.0,
    "energy": 0.0,
    "energy_center": 0.0,
    "capacity": None,
    "capacity_rate": 0.25,
    "capacity_window": 2000,
}


def test_a_vocabulary_head_saved_with_the_removed_settings_unused_loads(tmp_path: Path) -> None:
    head = VocabularyPooling(40, shift=1.0, fan_out=4, special_token_ids=[0])
    _saved_config(head, tmp_path, UNUSED)

    loaded = VocabularyPooling.load(str(tmp_path))

    assert loaded.get_config_dict() == head.get_config_dict()


@pytest.mark.parametrize("used", [{"probability_threshold": 0.02}, {"capacity": 0.05}])
def test_a_vocabulary_head_that_used_a_removed_setting_names_the_release_to_load_it_with(
    tmp_path: Path, used: dict[str, object]
) -> None:
    _saved_config(VocabularyPooling(40, fan_out=4), tmp_path, UNUSED | used)

    with pytest.raises(ValueError, match=rf"{next(iter(used))}.*muscari\[retrieval\]==1\.1\.0"):
        VocabularyPooling.load(str(tmp_path))
