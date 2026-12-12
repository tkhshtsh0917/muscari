"""Operations on a language-model head: norms, rescaling, grafting and bias suppression."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModel, AutoModelForMaskedLM

pytest.importorskip("sentence_transformers")


from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer  # noqa: E402

from muscari.cli import main  # noqa: E402
from muscari.heads import (  # noqa: E402
    build_vocabulary_encoder,
    graft_head,
    head_norms,
    rescale_head,
    suppress_tokens,
)

TEXTS = ["東京 求人 検索", "名古屋 営業 経験"]


def test_rescaling_divides_the_shared_projection_once_and_keeps_it_tied(tiny_mlm_dir: Path) -> None:
    model = AutoModelForMaskedLM.from_pretrained(str(tiny_mlm_dir))
    before = model.get_output_embeddings().weight.detach().clone()
    bias = model.get_output_embeddings().bias.detach().clone()
    norms = head_norms(model)

    rescale_head(model, 4.0)

    projection = model.get_output_embeddings()
    assert norms["tied"] is True and projection.weight is model.get_input_embeddings().weight
    assert torch.allclose(projection.weight, before / 4) and torch.equal(projection.bias, bias)
    assert head_norms(model)["mean_row_norm"] == pytest.approx(norms["mean_row_norm"] / 4, rel=1e-5)
    assert norms["max_row_norm"] >= norms["mean_row_norm"] == pytest.approx(float(before.norm(dim=1).mean()))
    with pytest.raises(ValueError, match="positive"):
        rescale_head(model, 0.0)
    with pytest.raises(ValueError, match="language-model head"):
        head_norms(AutoModel.from_pretrained(str(tiny_mlm_dir)))


def test_a_divided_head_gives_smaller_logits_before_the_shift_is_chosen(tiny_mlm_dir: Path) -> None:
    plain = build_vocabulary_encoder(
        str(tiny_mlm_dir), shift="auto", shift_texts=TEXTS, shift_quantile=0.9, device="cpu"
    )
    divided = build_vocabulary_encoder(
        str(tiny_mlm_dir), shift="auto", shift_texts=TEXTS, shift_quantile=0.9, head_divisor=8.0, device="cpu"
    )
    wrapped = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )

    assert head_norms(divided)["mean_row_norm"] == pytest.approx(head_norms(plain)["mean_row_norm"] / 8, rel=1e-5)
    assert divided[-1].shift != pytest.approx(plain[-1].shift)
    assert head_norms(wrapped) == head_norms(wrapped[0])  # a model, its first module or the inner model


def test_a_grafted_model_has_the_encoder_of_one_checkpoint_and_the_head_of_the_other(
    tiny_mlm_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    donor = AutoModelForMaskedLM.from_pretrained(str(tiny_mlm_dir))
    torch.manual_seed(7)
    backbone = AutoModel.from_pretrained(str(tiny_mlm_dir))  # same architecture, with a pooler, other weights
    with torch.no_grad():
        for parameter in backbone.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    backbone.save_pretrained(tmp_path / "backbone")

    grafted = graft_head(tmp_path / "backbone", tiny_mlm_dir)

    encoder = grafted.base_model.state_dict()
    assert all(torch.equal(encoder[name], tensor) for name, tensor in backbone.state_dict().items() if name in encoder)
    assert grafted.get_output_embeddings().weight is grafted.get_input_embeddings().weight
    assert torch.equal(grafted.get_input_embeddings().weight, backbone.get_input_embeddings().weight)
    assert torch.equal(grafted.get_output_embeddings().bias, donor.get_output_embeddings().bias)
    assert torch.equal(grafted.cls.predictions.transform.dense.weight, donor.cls.predictions.transform.dense.weight)

    main(
        [
            "graft-head",
            *("--backbone", str(tiny_mlm_dir)),  # carries a tokenizer
            *("--head-from", str(tiny_mlm_dir)),
            *("--divisor", "2"),
            *("--out-dir", str(tmp_path / "grafted")),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    saved = AutoModelForMaskedLM.from_pretrained(str(tmp_path / "grafted"))
    assert report["out"] == "grafted" and report["divisor"] == 2.0 and report["tied"] is True
    assert torch.allclose(saved.get_output_embeddings().weight, donor.get_output_embeddings().weight / 2)
    assert (tmp_path / "grafted" / "tokenizer.json").is_file()

    small = AutoModel.from_pretrained(str(tiny_mlm_dir))
    small.encoder.layer = small.encoder.layer[:1]
    small.config.num_hidden_layers = 1
    small.save_pretrained(tmp_path / "small")
    with pytest.raises(ValueError, match="encoders differ"):
        graft_head(tmp_path / "small", tiny_mlm_dir)


def test_suppressed_tokens_never_appear_in_a_vector(tiny_mlm_dir: Path) -> None:
    model = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask"), SpladePooling("max")], device="cpu"
    )
    before = model.encode_document(TEXTS, convert_to_sparse_tensor=False)
    active = before.sum(dim=0).nonzero().reshape(-1).tolist()
    chosen = active[:3]

    suppress_tokens(model, chosen)

    after = model.encode_document(TEXTS, convert_to_sparse_tensor=False)
    assert len(active) > 3 and (before[:, chosen] > 0).any()
    assert torch.equal(after[:, chosen], torch.zeros(len(TEXTS), 3))
    assert torch.allclose(after[:, active[3:]], before[:, active[3:]], atol=1e-6)
