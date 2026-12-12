"""Shared pieces of the tests of the SAE head: texts, a random SAE and a dense reference."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, load_sae, save_topk_sae

if TYPE_CHECKING:
    from muscari import ExportedSAE


pytest.importorskip("sentence_transformers")


TEXTS = ["東京 求人 検索", "名古屋 営業", "在宅 勤務 経験 資格 正社員", "給与"]


SPECIAL = [0, 2, 3]  # padding, classifier and separator; the unknown token (1) is content


@pytest.fixture
def random_sae(tmp_path: Path) -> ExportedSAE:
    torch.manual_seed(42)
    return load_sae(save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32}))


def dense_reference(
    states: torch.Tensor, keep: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, k: int
) -> torch.Tensor:
    """Pooled vectors computed the plain way, with every intermediate tensor dense."""
    pre = states @ weight.T + bias
    values, indices = pre.topk(k, dim=-1)
    features = torch.zeros_like(pre).scatter(-1, indices, torch.log1p(values.relu()))
    return features.masked_fill(~keep.unsqueeze(-1), 0.0).amax(dim=1)


def features_for(
    states: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, **extra: Any
) -> dict[str, Any]:
    return {"token_embeddings": states, "input_ids": input_ids, "attention_mask": attention_mask, **extra}
