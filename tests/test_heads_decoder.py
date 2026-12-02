"""A decoder language model as the encoder: inner layers, bidirectional attention, an SAE on top."""

from __future__ import annotations

import pytest
import torch
from tiny import HIDDEN_SIZE, build_tiny_decoder
from transformers import AutoModel

from muscari import TopKSAE, load_sae, save_topk_sae

pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402

from muscari.heads import DecoderTransformer, build_sparse_encoder  # noqa: E402

TEXTS = ["東京 求人 検索 営業 開発", "名古屋 給与"]


@pytest.fixture(scope="module")
def decoder_dir(tmp_path_factory):
    return build_tiny_decoder(tmp_path_factory.mktemp("tiny-decoder"))


def states(module, texts):
    features = module.preprocess(texts)
    with torch.no_grad():
        return module(dict(features))["token_embeddings"], features


def test_an_inner_layer_is_returned_before_the_final_norm_and_the_rest_is_dropped(decoder_dir, tmp_path):
    full = DecoderTransformer(str(decoder_dir))
    inner = DecoderTransformer(str(decoder_dir), state_layer=2)
    final_states, features = states(full, TEXTS)
    inner_states, _ = states(inner, TEXTS)
    with torch.no_grad():
        reference = AutoModel.from_pretrained(str(decoder_dir))(
            input_ids=features["input_ids"], attention_mask=features["attention_mask"], output_hidden_states=True
        )

    assert torch.allclose(final_states, reference.last_hidden_state, atol=1e-6)
    assert torch.allclose(inner_states, reference.hidden_states[2], atol=1e-6)
    assert len(inner.model.layers) == 2 and inner.model.config.num_hidden_layers == 2

    inner.save(str(tmp_path / "saved"))
    loaded = DecoderTransformer.load(str(tmp_path / "saved"))
    assert (loaded.state_layer, loaded.bidirectional, len(loaded.model.layers)) == (2, False, 2)
    assert torch.allclose(states(loaded, TEXTS)[0], inner_states, atol=1e-6)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="state_layer"):
            DecoderTransformer(str(decoder_dir), state_layer=bad)


def test_bidirectional_attention_lets_early_tokens_see_later_ones_and_ignores_padding(decoder_dir):
    causal = DecoderTransformer(str(decoder_dir), state_layer=3)
    both = DecoderTransformer(str(decoder_dir), state_layer=3, bidirectional=True)
    changed = [TEXTS[0].rsplit(" ", 1)[0] + " 経理", TEXTS[1]]  # only the last word of the first text differs

    causal_states, features = states(causal, TEXTS)
    both_states, _ = states(both, TEXTS)
    first = slice(0, 3)  # the start token and the first two words of the first text

    assert torch.allclose(states(causal, changed)[0][0, first], causal_states[0, first], atol=1e-6)
    assert not torch.allclose(states(both, changed)[0][0, first], both_states[0, first], atol=1e-4)
    # A padded row equals the same text encoded alone.
    kept = features["attention_mask"][1].bool()
    assert not kept.all()
    assert torch.allclose(both_states[1][kept], states(both, TEXTS[1:])[0][0], atol=1e-5)


def test_an_sae_of_an_inner_layer_gives_a_retriever_that_reloads(decoder_dir, tmp_path):
    torch.manual_seed(42)
    sae = load_sae(save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"layer": 2, "max_seq_length": 32}))

    model = build_sparse_encoder(sae, str(decoder_dir), bidirectional=True, device="cpu")
    vectors = model.encode_document(TEXTS, convert_to_sparse_tensor=False)

    inner, features = states(DecoderTransformer(str(decoder_dir), state_layer=2, bidirectional=True), TEXTS)
    content = features["attention_mask"].bool() & (features["input_ids"] != model.tokenizer.bos_token_id)
    expected = torch.log1p(sae.encode(inner)).masked_fill(~content.unsqueeze(-1), 0.0).amax(dim=1)
    assert isinstance(model[0], DecoderTransformer) and (model[0].state_layer, model[0].bidirectional) == (2, True)
    assert vectors.shape == (2, 96) and torch.allclose(vectors, expected, atol=1e-5)

    model.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert isinstance(loaded[0], DecoderTransformer) and len(loaded[0].model.layers) == 2
    assert torch.allclose(loaded.encode_document(TEXTS, convert_to_sparse_tensor=False), vectors, atol=1e-6)


def test_an_inner_layer_of_an_encoder_works_the_same_way(tiny_model_dir):
    inner = DecoderTransformer(str(tiny_model_dir), state_layer=1)
    inner_states, features = states(inner, TEXTS)
    with torch.no_grad():
        reference = AutoModel.from_pretrained(str(tiny_model_dir))(
            input_ids=features["input_ids"], attention_mask=features["attention_mask"], output_hidden_states=True
        )

    assert torch.allclose(inner_states, reference.hidden_states[1], atol=1e-6)


def test_adapters_train_on_a_cut_bidirectional_decoder_and_the_model_reloads(decoder_dir, tmp_path):
    pytest.importorskip("peft")
    import importlib
    import json
    import sys
    from pathlib import Path

    from tiny import make_rows, write_jsonl

    examples = str(Path(__file__).resolve().parents[1] / "examples")
    sys.path.insert(0, examples)
    try:
        example = importlib.import_module("train_retriever")
    finally:
        sys.path.remove(examples)
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"layer": 2, "max_seq_length": 32})
    rows = [{**row, "score.pos": 4.0, "score.neg": [1.0, 0.0]} for row in make_rows(48)]
    train = write_jsonl(tmp_path / "train.jsonl", rows)
    candidates = [
        {"q_id": f"q{index}", "query": row["anc"], "text": text, "label": label}
        for index, row in enumerate(make_rows(8, seed=7))
        for text, label in ((row["neg"][0], 0), (row["pos"], 1))
    ]
    rerank = write_jsonl(tmp_path / "rerank.jsonl", candidates)
    recipe = Path(example.__file__).parent / "recipes" / "splare.args"
    args = example.build_parser().parse_args(
        [
            f"@{recipe}",
            *("--sae", str(sae_dir), "--model", str(decoder_dir), "--out", str(tmp_path / "out")),
            *("--data-files", str(train), "--query-column", "anc", "--positive-column", "pos"),
            *("--negative-column", "neg", "--negatives", "2"),
            *("--positive-score-column", "score.pos", "--negative-score-column", "score.neg"),
            *("--lora-rank", "4", "--lora-targets", "q_proj", "v_proj"),
            *("--max-steps", "3", "--batch-size", "4", "--gradient-accumulation", "1", "--learning-rate", "1e-2"),
            *("--max-seq-length", "32", "--no-bf16", "--device", "cpu"),
            *("--eval-files", str(rerank), "--eval-group-column", "q_id", "--eval-queries", "0"),
        ]
    )
    written = example.build_parser().parse_args([f"@{recipe}", "--out", "x", "--data-files", "x"])

    result = example.run(args)

    assert (written.lora_rank, written.student_temperature, written.contrastive_weight) == (64, 80.0, 0.0)
    assert written.bidirectional and example.regularizer_weights(written) == (1e-4, 1e-4)
    assert result["bidirectional"] is True and result["lora_rank"] == 4
    assert (
        0
        < result["trainable_parameters"]
        < sum(p.numel() for p in AutoModel.from_pretrained(str(decoder_dir)).parameters())
    )
    assert json.loads((tmp_path / "out" / "results.json").read_text())["head"] == "sae"

    trained = SparseEncoder(str(tmp_path / "out" / "model"), device="cpu", trust_remote_code=True)
    assert isinstance(trained[0], DecoderTransformer) and (trained[0].state_layer, trained[0].bidirectional) == (
        2,
        True,
    )
    plain = build_sparse_encoder(load_sae(sae_dir), str(decoder_dir), bidirectional=True, device="cpu")
    after = trained.encode_document(TEXTS, convert_to_sparse_tensor=False)
    assert after.shape == (2, 96) and not torch.allclose(
        after, plain.encode_document(TEXTS, convert_to_sparse_tensor=False)
    )


def test_masked_next_token_prediction_adapts_a_decoder_and_saves_it_merged(decoder_dir, tmp_path):
    pytest.importorskip("peft")
    import importlib.util
    from pathlib import Path

    from tiny import WORDS, make_rows

    spec = importlib.util.spec_from_file_location(
        "muscari_adapt_bidirectional", Path(__file__).resolve().parents[1] / "examples" / "adapt_bidirectional.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    input_ids = torch.tensor([[2, 5, 6, 7, 8, 9], [2, 5, 6, 0, 0, 0]])
    attention = (input_ids != 0).long()
    masked, labels = script.mask_tokens(input_ids, attention, 4, 1.0, [0, 2], torch.Generator().manual_seed(0))
    assert masked.tolist() == [[2, 4, 4, 4, 4, 4], [2, 4, 4, 0, 0, 0]]  # all but the start token and the padding
    assert labels.tolist() == [[-100, 5, 6, 7, 8, 9], [-100, 5, 6, -100, -100, -100]]

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(row["pos"] for row in make_rows(40)) + "\n", encoding="utf-8")
    result = script.run(
        script.build_parser().parse_args(
            [
                *("--model", str(decoder_dir), "--out", str(tmp_path / "adapted"), "--data-files", str(corpus)),
                *("--mask-token", WORDS[0], "--mask-share", "0.3", "--max-steps", "6", "--batch-size", "8"),
                *("--max-seq-length", "16", "--learning-rate", "1e-2", "--lora-rank", "4"),
                *("--lora-targets", "q_proj", "v_proj", "--device", "cpu"),
            ]
        )
    )

    assert (
        result["max_steps"] == 6
        and result["log"][-1]["step"] == 6
        and (tmp_path / "adapted" / "adaptation.json").is_file()
    )
    before = states(DecoderTransformer(str(decoder_dir), bidirectional=True), TEXTS)[0]
    after = states(DecoderTransformer(str(tmp_path / "adapted"), bidirectional=True), TEXTS)[0]
    assert after.shape == before.shape and not torch.allclose(after, before, atol=1e-5)
    with pytest.raises(SystemExit, match="mask-token"):
        script.run(
            script.build_parser().parse_args(
                ["--model", str(decoder_dir), "--out", str(tmp_path / "x"), "--data-files", str(corpus)]
            )
        )
