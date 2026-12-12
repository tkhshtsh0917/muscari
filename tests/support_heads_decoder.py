"""Shared pieces of the decoder-model tests: a tiny decoder and its states."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tiny import build_tiny_decoder

if TYPE_CHECKING:
    from muscari.heads import DecoderTransformer


pytest.importorskip("sentence_transformers")


TEXTS = ["東京 求人 検索 営業 開発", "名古屋 給与"]


@pytest.fixture(scope="module")
def decoder_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_decoder(tmp_path_factory.mktemp("tiny-decoder"))


def layer_count(transformer: DecoderTransformer) -> int:
    """How many decoder layers ``transformer`` keeps."""
    layers = transformer.model.layers
    assert isinstance(layers, torch.nn.ModuleList)
    return len(layers)


def states(module: DecoderTransformer, texts: list[str]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    features = module.preprocess(texts)
    with torch.no_grad():
        return module(dict(features))["token_embeddings"], features
