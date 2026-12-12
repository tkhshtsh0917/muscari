"""The export format: files, configuration and what is refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from support_export import signed_identity_sae

from muscari import TopKSAE, load_sae, save_topk_sae
from muscari.sae import CONFIG_NAME, WEIGHTS_NAME


def test_exported_topk_sae_reproduces_the_trained_module(tmp_path: Path) -> None:
    torch.manual_seed(42)
    sae = TopKSAE(12, 40, 5)
    with torch.no_grad():
        sae.b_dec.normal_()
        sae.encoder.bias.normal_()
    x = torch.randn(33, 12)

    exported = load_sae(save_topk_sae(tmp_path, sae, {"trainer": "test"}))

    with torch.no_grad():
        assert torch.allclose(exported(x), sae(x), atol=1e-5)
    assert exported.config["k"] == 5
    assert exported.config["activation"] == "topk"
    assert (exported.d_in, exported.num_latents) == (12, 40)


def test_file_layout_folds_b_dec_into_the_encoder_bias(tmp_path: Path) -> None:
    torch.manual_seed(42)
    sae = TopKSAE(6, 10, 2)
    with torch.no_grad():
        sae.b_dec.normal_()
    save_topk_sae(tmp_path, sae, {})

    tensors = load_file(tmp_path / WEIGHTS_NAME)
    config = json.loads((tmp_path / CONFIG_NAME).read_text(encoding="utf-8"))

    assert {name: tuple(tensor.shape) for name, tensor in tensors.items()} == {
        "encoder.weight": (10, 6),
        "encoder.bias": (10,),
        "decoder.weight": (6, 10),
        "decoder.bias": (6,),
    }
    assert torch.allclose(tensors["encoder.bias"], -(sae.encoder.weight @ sae.b_dec), atol=1e-6)
    assert config["d_in"] == 6 and config["num_latents"] == 10 and config["format_version"] == 1


def test_config_keeps_non_ascii_provenance_readable(tmp_path: Path) -> None:
    torch.manual_seed(42)
    save_topk_sae(tmp_path, TopKSAE(4, 8, 2), {"columns": {"anc": "検索クエリ: "}})

    assert "検索クエリ: " in (tmp_path / CONFIG_NAME).read_text(encoding="utf-8")


def test_inconsistent_tensors_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="decoder.weight"):
        signed_identity_sae(tmp_path, decoder_weight=torch.zeros(8, 4))
    with pytest.raises(ValueError, match="bias"):
        signed_identity_sae(tmp_path, encoder_bias=torch.zeros(3))
    with pytest.raises(ValueError, match="'k'"):
        signed_identity_sae(tmp_path, config={})


def test_newer_format_versions_are_refused(tmp_path: Path) -> None:
    signed_identity_sae(tmp_path)
    path = tmp_path / CONFIG_NAME
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, "format_version": 99}), encoding="utf-8")

    with pytest.raises(ValueError, match="format version"):
        load_sae(tmp_path)


def test_a_jumprelu_sae_never_returns_a_negative_activation(tmp_path: Path) -> None:
    """A threshold below zero lets a negative pre-activation through unless the ReLU is applied as well."""
    from muscari import load_sae
    from muscari.sae import save_sae

    torch.manual_seed(0)
    directory = save_sae(
        tmp_path / "sae",
        encoder_weight=torch.randn(12, 6),
        encoder_bias=torch.zeros(12),
        decoder_weight=torch.randn(6, 12),
        decoder_bias=torch.zeros(6),
        threshold=torch.full((12,), -1.0),
        config={},
    )
    activations = load_sae(directory).encode(torch.randn(50, 6))

    assert float(activations.min()) == 0.0 and bool((activations > 0).any())


@pytest.mark.parametrize(
    ("setting", "folded"),
    [({}, True), ({"apply_b_dec_to_input": True}, True), ({"apply_b_dec_to_input": False}, False)],
)
def test_a_saelens_config_without_the_decoder_bias_setting_is_read_as_saelens_reads_it(
    tmp_path: Path, setting: dict[str, bool], folded: bool
) -> None:
    """SAELens subtracts the decoder bias from the input by default; a config that leaves the key out means that."""
    from safetensors.torch import save_file

    from muscari.sae import save_saelens_sae

    torch.manual_seed(0)
    state = {
        "W_enc": torch.randn(6, 12),
        "W_dec": torch.randn(12, 6),
        "b_enc": torch.randn(12),
        "b_dec": torch.randn(6),
    }
    source = tmp_path / "saelens"
    source.mkdir()
    save_file(state, source / "sae_weights.safetensors")
    (source / "cfg.json").write_text(json.dumps({"k": 3, "architecture": "topk", **setting}), encoding="utf-8")

    sae = load_sae(save_saelens_sae(tmp_path / "out", source, {}))
    expected = state["b_enc"] - state["b_dec"] @ state["W_enc"] if folded else state["b_enc"]

    assert torch.allclose(sae.encoder_bias, expected, atol=1e-6)
