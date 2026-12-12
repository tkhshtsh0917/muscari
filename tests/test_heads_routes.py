"""Separate encoders for queries and documents: combining, stitching an SAE head, saving and loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tiny import DOCUMENT_PROMPT, HIDDEN_SIZE, QUERY_PROMPT, build_tiny_encoder, make_rows, perfect_sae

from muscari import EncoderActivationSource

if TYPE_CHECKING:
    from muscari import EncodedBatch

pytest.importorskip("sentence_transformers")


from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402

from muscari.evaluation.models import load_model, needs_remote_code  # noqa: E402
from muscari.heads import (  # noqa: E402
    SAEPooling,
    build_asymmetric_sae_encoder,
    build_vocabulary_encoder,
    combine_encoders,
    fit_state_map,
    head_of,
    is_asymmetric,
    route_modules,
    stitched_query_head,
)

SMALL = 16
QUERIES = [str(row["anc"]) for row in make_rows(24)]
DOCUMENTS = [str(row["pos"]) for row in make_rows(8)]


@pytest.fixture(scope="module")
def small_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_encoder(tmp_path_factory.mktemp("small"), hidden_size=SMALL, seed=7)


@pytest.fixture(scope="module")
def small_mlm_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_encoder(tmp_path_factory.mktemp("small-mlm"), with_head=True, hidden_size=SMALL, seed=7)


def dense(model: SparseEncoder, method: str, texts: list[str]) -> torch.Tensor:
    return getattr(model, method)(texts, convert_to_tensor=True, convert_to_sparse_tensor=False)


def test_vocabulary_heads_of_two_encoders_combine_and_keep_their_own_side(
    small_mlm_dir: Path, tiny_mlm_dir: Path, tmp_path: Path
) -> None:
    query = build_vocabulary_encoder(str(small_mlm_dir), fan_out=4, prompts={"query": QUERY_PROMPT}, device="cpu")
    document = build_vocabulary_encoder(
        str(tiny_mlm_dir), fan_out=6, prompts={"document": DOCUMENT_PROMPT}, device="cpu"
    )
    model = combine_encoders(query, document)

    assert is_asymmetric(model) and not is_asymmetric(document)
    assert model.prompts["query"] == QUERY_PROMPT and model.prompts["document"] == DOCUMENT_PROMPT
    assert (head_of(model, "query").fan_out, head_of(model, "document").fan_out) == (4, 6)
    assert route_modules(model, "query")[0].auto_model.config.hidden_size == SMALL
    assert torch.equal(dense(model, "encode_query", QUERIES), dense(query, "encode_query", QUERIES))
    assert torch.equal(dense(model, "encode_document", DOCUMENTS), dense(document, "encode_document", DOCUMENTS))

    model.save(str(tmp_path / "model"))
    loaded = load_model(str(tmp_path / "model"), device="cpu")
    assert not needs_remote_code(str(tmp_path / "model"))
    assert torch.equal(dense(loaded, "encode_query", QUERIES), dense(model, "encode_query", QUERIES))
    assert torch.equal(dense(loaded, "encode_document", DOCUMENTS), dense(model, "encode_document", DOCUMENTS))


def test_encoders_that_cannot_share_dimensions_are_refused(small_dir: Path, tiny_mlm_dir: Path, tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path / "sae")
    vocabulary = build_vocabulary_encoder(str(tiny_mlm_dir), device="cpu")
    latents = SparseEncoder(
        modules=[*build_vocabulary_encoder(str(tiny_mlm_dir), device="cpu")][:1] + [SAEPooling.from_sae(sae)],
        device="cpu",
    )

    with pytest.raises(ValueError, match="dimensions"):
        combine_encoders(latents, vocabulary)


def test_a_fitted_map_recovers_a_linear_relation_between_two_encoders(small_dir: Path) -> None:
    small = EncoderActivationSource.from_pretrained(str(small_dir), max_seq_length=32, device="cpu")
    texts = [("", text) for text in QUERIES]

    # The "large" encoder is the small one seen through a known linear map.
    true_weight, true_offset = torch.randn(SMALL, HIDDEN_SIZE), torch.randn(HIDDEN_SIZE)

    class Mapped:
        d_in = HIDDEN_SIZE

        def encode_texts(self, kinds: list[str], batch: list[str]) -> EncodedBatch:
            encoded = small.encode_texts(kinds, batch)
            return encoded._replace(activations=encoded.activations @ true_weight + true_offset)

    # A stand-in with the two members that fit_state_map reads.
    weight, offset = fit_state_map(small, cast(EncoderActivationSource, Mapped()), texts, ridge=1e-8)

    states = small.encode_batch(QUERIES)
    assert torch.allclose(states @ weight + offset, states @ true_weight + true_offset, atol=1e-2)


def test_a_stitched_head_starts_from_the_sae_seen_through_the_map(tmp_path: Path) -> None:
    sae = perfect_sae(tmp_path / "sae")
    weight, offset = torch.randn(SMALL, HIDDEN_SIZE), torch.randn(HIDDEN_SIZE)
    head = stitched_query_head(sae, weight, offset, special_token_ids=[])
    states = torch.randn(5, SMALL)

    expected = (states @ weight + offset) @ sae.encoder_weight.T + sae.encoder_bias
    assert head.trainable and head.d_in == SMALL and head.num_latents == sae.num_latents
    assert torch.allclose(states @ head.encoder_weight.T + head.encoder_bias, expected, atol=1e-4)


def test_an_asymmetric_sae_encoder_trains_only_what_it_should_and_reloads(
    small_dir: Path, tiny_model_dir: Path, tmp_path: Path
) -> None:
    sae = perfect_sae(tmp_path / "sae")
    model = build_asymmetric_sae_encoder(
        sae,
        str(small_dir),
        QUERIES,
        str(tiny_model_dir),
        prompts={"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT},
        max_seq_length=32,
        device="cpu",
    )
    query_head, document_head = head_of(model, "query"), head_of(model, "document")

    assert (query_head.d_in, document_head.d_in) == (SMALL, HIDDEN_SIZE)
    assert query_head.encoder_weight.requires_grad and not document_head.encoder_weight.requires_grad
    queries, documents = dense(model, "encode_query", QUERIES), dense(model, "encode_document", DOCUMENTS)
    assert queries.shape[1] == documents.shape[1] == sae.num_latents and bool((queries > 0).any())

    model.save(str(tmp_path / "model"))
    loaded = load_model(str(tmp_path / "model"), device="cpu")
    assert torch.allclose(dense(loaded, "encode_query", QUERIES), queries, atol=1e-6)
    assert torch.allclose(dense(loaded, "encode_document", DOCUMENTS), documents, atol=1e-6)


def test_a_routed_model_with_a_foreign_module_needs_remote_code(
    small_mlm_dir: Path, tiny_mlm_dir: Path, tmp_path: Path
) -> None:
    query = build_vocabulary_encoder(str(small_mlm_dir), device="cpu")
    document = build_vocabulary_encoder(str(tiny_mlm_dir), device="cpu")
    combine_encoders(query, document).save(str(tmp_path / "model"))

    config_file = tmp_path / "model" / "router_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["types"]["query_1_VocabularyPooling"] = "elsewhere.heads.Pooling"
    config_file.write_text(json.dumps(config), encoding="utf-8")

    assert needs_remote_code(str(tmp_path / "model"))
