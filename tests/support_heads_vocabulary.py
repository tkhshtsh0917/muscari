"""Shared pieces of the tests of the vocabulary head."""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest
from tiny import make_rows

pytest.importorskip("sentence_transformers")


TEXTS = [row["pos"] for row in make_rows(6)]


@pytest.fixture(scope="module")
def head_module() -> ModuleType:
    return importlib.import_module("muscari.heads.vocabulary")
