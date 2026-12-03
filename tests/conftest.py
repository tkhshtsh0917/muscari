"""Shared fixtures: a tiny offline encoder, so no test needs a download."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from tiny import build_tiny_encoder

from muscari import EncoderActivationSource

# Fixtures that several test modules of one area share live in support modules. Those of the
# optional extras are registered only where the extra is installed; without it their tests skip.
_FIXTURE_MODULES = {
    "support_accelerators": (),
    "support_cli": (),
    "support_evaluation": ("sentence_transformers",),
    "support_heads_decoder": ("sentence_transformers",),
    "support_heads_sae": ("sentence_transformers",),
    "support_heads_vocabulary": ("sentence_transformers",),
    "support_recipe": ("sentence_transformers", "accelerate"),
}
pytest_plugins = [
    module
    for module, needs in _FIXTURE_MODULES.items()
    if all(importlib.util.find_spec(name) is not None for name in needs)
]


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_encoder(tmp_path_factory.mktemp("tiny-encoder"))


@pytest.fixture(scope="session")
def tiny_mlm_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_encoder(tmp_path_factory.mktemp("tiny-mlm"), with_head=True)


@pytest.fixture
def source(tiny_model_dir: Path) -> EncoderActivationSource:
    return EncoderActivationSource.from_pretrained(
        str(tiny_model_dir),
        text_batch_size=8,
        max_seq_length=32,
        device="cpu",
    )
