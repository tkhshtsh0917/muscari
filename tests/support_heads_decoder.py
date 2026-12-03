"""Shared pieces of the decoder-model tests: a tiny decoder and its states."""

from __future__ import annotations

import pytest
import torch
from tiny import build_tiny_decoder

pytest.importorskip("sentence_transformers")


TEXTS = ["東京 求人 検索 営業 開発", "名古屋 給与"]


@pytest.fixture(scope="module")
def decoder_dir(tmp_path_factory):
    return build_tiny_decoder(tmp_path_factory.mktemp("tiny-decoder"))


def states(module, texts):
    features = module.preprocess(texts)
    with torch.no_grad():
        return module(dict(features))["token_embeddings"], features
