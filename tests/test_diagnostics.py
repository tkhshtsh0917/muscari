"""The diagnostics must report exactly what a direct computation on the same vectors and scores gives."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F
from tiny import make_rows

if TYPE_CHECKING:
    from sentence_transformers.sparse_encoder import SparseEncoder


pytest.importorskip("sentence_transformers")


from muscari.evaluation.diagnostics import contrastive_report, head_report, logit_report, teacher_report  # noqa: E402
from muscari.heads import build_vocabulary_encoder, estimate_shift, sample_content_logits  # noqa: E402

ROWS = make_rows(12, seed=3)
QUERIES = [row["anc"] for row in ROWS]
DOCUMENTS = [row["pos"] for row in ROWS]


@pytest.fixture(scope="module")
def model(tiny_mlm_dir: Path) -> SparseEncoder:
    return build_vocabulary_encoder(str(tiny_mlm_dir), shift=0.0, fan_out=4, max_seq_length=32, device="cpu")


def _vectors(model: SparseEncoder, texts: list[str], kind: str) -> torch.Tensor:
    encode = model.encode_query if kind == "query" else model.encode_document
    return encode(texts, convert_to_tensor=True, convert_to_sparse_tensor=False).float().cpu()


def test_the_head_report_counts_what_the_vectors_hold(model: SparseEncoder) -> None:
    report = head_report(model, QUERIES, DOCUMENTS, dense_share=0.5)

    queries, documents = _vectors(model, QUERIES, "query"), _vectors(model, DOCUMENTS, "document")
    assert report["dimensions"] == documents.shape[1]
    assert report["document"]["texts"] == len(DOCUMENTS)
    assert report["document"]["nonzero_mean"] == pytest.approx(float((documents > 0).sum(dim=1).float().mean()))
    assert report["document"]["density"] == pytest.approx(float((documents > 0).float().mean()))
    assert report["document"]["weight_max"] == pytest.approx(float(documents.max()))
    share = (documents > 0).float().mean(dim=0)
    assert report["document"]["dense_dimensions"] == int((share >= 0.5).sum())
    assert report["document"]["unused_dimensions"] == int((share == 0).sum())
    assert report["document"]["flops_regulariser"] == pytest.approx(float(documents.mean(dim=0).square().sum()))
    assert report["avg_flops"] == pytest.approx(float(((queries > 0).float().mean(dim=0) * share).sum()))
    with pytest.raises(ValueError, match="at least one"):
        head_report(model, [], DOCUMENTS)


def test_the_logit_report_agrees_with_the_shift_estimate(model: SparseEncoder, tiny_mlm_dir: Path) -> None:
    report = logit_report(model, DOCUMENTS, quantiles=(0.5, 0.9), shifts=(1.5,))

    values = sample_content_logits(model, DOCUMENTS)
    assert report["sampled_logits"] == values.numel()
    assert report["quantiles"]["0.9"] == pytest.approx(estimate_shift(model, DOCUMENTS, quantile=0.9))
    assert report["active_share"]["0.0"] == pytest.approx(float((values > 0).float().mean()))
    assert report["active_share"]["1.5"] == pytest.approx(float((values > 1.5).float().mean()))
    assert report["active_share"]["0.0"] >= report["active_share"]["1.5"]
    assert (report["shift"], report["fan_out"]) == (0.0, 4)

    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    plain = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )
    with pytest.raises(TypeError, match="VocabularyPooling"):
        logit_report(plain, DOCUMENTS)


def test_the_contrastive_report_is_the_cross_entropy_of_the_scaled_scores(model: SparseEncoder) -> None:
    report = contrastive_report(model, QUERIES, DOCUMENTS, scales=(1.0, 0.25), batch_size=len(QUERIES))

    scores = _vectors(model, QUERIES, "query") @ _vectors(model, DOCUMENTS, "document").T
    target = torch.arange(len(QUERIES))
    assert report["pairs"] == len(QUERIES)
    assert report["chance_loss"] == pytest.approx(math.log(len(QUERIES)))
    assert report["scales"]["1.0"]["loss"] == pytest.approx(float(F.cross_entropy(scores, target)), rel=1e-5)
    assert report["scales"]["0.25"]["loss"] == pytest.approx(float(F.cross_entropy(scores * 0.25, target)), rel=1e-5)
    assert report["scales"]["0.25"]["positive_probability"] == pytest.approx(
        float(torch.softmax(scores * 0.25, dim=1).diagonal().mean()), rel=1e-5
    )
    assert report["accuracy"] == pytest.approx(float((scores.argmax(dim=1) == target).float().mean()))
    assert report["positive_score_mean"] == pytest.approx(float(scores.diagonal().mean()), rel=1e-5)

    # Smaller batches leave out the pairs of other batches; a last batch of one pair has no negative.
    split = contrastive_report(model, QUERIES[:9], DOCUMENTS[:9], scales=(1.0,), batch_size=4)
    assert split["pairs"] == 8
    with pytest.raises(ValueError, match="one positive per query"):
        contrastive_report(model, QUERIES, DOCUMENTS[:-1])


def test_the_teacher_report_describes_margins_and_softmax_sharpness() -> None:
    report = teacher_report([2.0, 0.0], [[0.0, -1.0], [1.0, 0.5]], temperatures=(1.0, 100.0))

    assert (report["queries"], report["negatives"]) == (2, 2)
    assert report["margin_quantiles"]["0.5"] == pytest.approx(0.5)  # margins 2 and -1
    assert report["positive_not_first"] == pytest.approx(0.5)
    first = math.exp(2) / (math.exp(2) + 1 + math.exp(-1))
    second = 1 / (1 + math.exp(1) + math.exp(0.5))
    assert report["temperatures"]["1.0"]["positive_probability"] == pytest.approx((first + second) / 2)
    # A high temperature flattens the softmax towards the uniform distribution.
    assert report["temperatures"]["100.0"]["entropy"] == pytest.approx(report["max_entropy"], abs=1e-3)
    assert report["temperatures"]["1.0"]["entropy"] < report["temperatures"]["100.0"]["entropy"]

    sharp = teacher_report([0.999], [[0.001, 0.002]], probabilities=True, temperatures=(1.0,))
    assert sharp["positive_mean"] == pytest.approx(math.log(0.999 / 0.001))
    assert sharp["temperatures"]["1.0"]["nearly_one_hot"] == 1.0
    clamped = teacher_report([1.0], [[0.0]], probabilities=True, epsilon=1e-4)
    assert clamped["positive_mean"] == pytest.approx(math.log(0.9999 / 0.0001))
    with pytest.raises(ValueError, match="one row per positive"):
        teacher_report([1.0, 2.0], [[0.0]])
