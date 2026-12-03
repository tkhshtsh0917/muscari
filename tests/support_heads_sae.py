"""Shared pieces of the tests of the SAE head: texts, a random SAE and a dense reference."""

from __future__ import annotations

import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, load_sae, save_topk_sae

pytest.importorskip("sentence_transformers")


TEXTS = ["東京 求人 検索", "名古屋 営業", "在宅 勤務 経験 資格 正社員", "給与"]


SPECIAL = [0, 2, 3]  # padding, classifier and separator; the unknown token (1) is content


@pytest.fixture
def random_sae(tmp_path):
    torch.manual_seed(42)
    return load_sae(save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32}))


def dense_reference(states, keep, weight, bias, k):
    """Pooled vectors computed the plain way, with every intermediate tensor dense."""
    pre = states @ weight.T + bias
    values, indices = pre.topk(k, dim=-1)
    features = torch.zeros_like(pre).scatter(-1, indices, torch.log1p(values.relu()))
    return features.masked_fill(~keep.unsqueeze(-1), 0.0).amax(dim=1)


def features_for(states, input_ids, attention_mask, **extra):
    return {"token_embeddings": states, "input_ids": input_ids, "attention_mask": attention_mask, **extra}
