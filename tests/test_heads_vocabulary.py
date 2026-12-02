"""The vocabulary head must equal SPLADE when neutral and pool the SAE head's tokens otherwise."""

from __future__ import annotations

import importlib

import apis
import pytest
import torch
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT, make_rows

pytest.importorskip("sentence_transformers")

TEXTS = [row["pos"] for row in make_rows(6)]


@pytest.fixture(scope="module")
def head_module():
    return importlib.import_module("muscari.heads.vocabulary")


def _capture(model):
    """Record the features that reach the head and what it returns, batch by batch.

    ``encode`` sorts texts by length, so the head's rows are compared with its own inputs.
    """
    seen = []
    handle = model[-1].register_forward_hook(lambda module, args, output: seen.append(dict(output)))
    return seen, handle


def test_a_neutral_head_equals_splade_pooling(head_module, tiny_mlm_dir):
    from sentence_transformers.sparse_encoder import SparseEncoder
    from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

    neutral = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir),
        keep_special_tokens=True,
        include_prompt=True,
        query_prompt=QUERY_PROMPT,
        max_seq_length=32,
        device="cpu",
    )
    splade = SparseEncoder(
        modules=[Transformer(str(tiny_mlm_dir), transformer_task="fill-mask", max_seq_length=32), SpladePooling("max")],
        prompts={"query": QUERY_PROMPT},
        device="cpu",
    )

    ours = neutral.encode_query(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False)
    theirs = splade.encode_query(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False)

    assert neutral[-1].special_token_ids == [] and (ours > 0).any()
    assert torch.allclose(ours, theirs, atol=1e-6)


@pytest.mark.parametrize("fan_out", [None, 3])
def test_shift_and_fan_out_apply_to_content_tokens_only(head_module, tiny_mlm_dir, fan_out):
    model = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-0.5, fan_out=fan_out, document_prompt=DOCUMENT_PROMPT, max_seq_length=32, device="cpu"
    )
    seen, handle = _capture(model)
    model.encode_document(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False)
    handle.remove()

    features = seen[0]
    pooled = features["sentence_embedding"]
    special = torch.tensor(model[-1].special_token_ids)
    prompt_length = int(features["prompt_length"])
    assert prompt_length > 0 and special.numel() > 0
    for row in range(len(TEXTS)):
        positions = torch.arange(features["input_ids"].shape[1])
        attended = features["attention_mask"][row] > 0
        content = attended & ~torch.isin(features["input_ids"][row], special)
        content &= (attended.long().cumsum(0) - 1) >= prompt_length
        shifted = features["token_embeddings"][row, positions[content]].float() + 0.5
        if fan_out is not None:
            kept = shifted.topk(fan_out, dim=1)
            shifted = torch.full_like(shifted, -1.0).scatter(1, kept.indices, kept.values)
        expected = torch.log1p(torch.relu(shifted)).amax(dim=0)
        assert torch.allclose(pooled[row], expected, atol=1e-6)
        if fan_out is not None:
            assert int((pooled[row] > 0).sum()) <= fan_out * int(content.sum())


def test_gradients_reach_the_encoder_through_the_fan_out(head_module, tiny_mlm_dir):
    model = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-1.0, fan_out=2, max_seq_length=32, device="cpu"
    )
    model.train()
    features = model.preprocess(TEXTS[:2])
    pooled = model(features)["sentence_embedding"]
    pooled.sum().backward()

    gradients = [parameter.grad for parameter in model[0].parameters() if parameter.grad is not None]
    assert gradients and any(gradient.abs().sum() > 0 for gradient in gradients)


def test_the_estimated_shift_is_the_quantile_of_the_content_logits(head_module, tiny_mlm_dir):
    model = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), document_prompt=DOCUMENT_PROMPT, max_seq_length=32, device="cpu"
    )
    seen, handle = _capture(model)
    shift = head_module.estimate_shift(model, TEXTS, quantile=0.9, samples_per_batch=10**9, batch_size=64)
    handle.remove()

    logits, _, _ = model[-1]._content_tokens(seen[0])
    assert shift == pytest.approx(float(torch.quantile(logits.float().reshape(-1), 0.9)))
    built = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir),
        shift="auto",
        shift_texts=TEXTS,
        shift_quantile=0.9,
        document_prompt=DOCUMENT_PROMPT,
        device="cpu",
    )
    sampled = head_module.estimate_shift(built, TEXTS, quantile=0.9, samples_per_batch=50)
    assert built[-1].shift == pytest.approx(shift, rel=1e-5)
    assert abs(sampled - shift) < 1.0  # a small sample lands near the exact quantile
    with pytest.raises(ValueError, match="shift_texts"):
        head_module.build_vocabulary_encoder(str(tiny_mlm_dir), shift="auto")


def test_a_saved_vocabulary_model_reloads_through_the_evaluation_script(head_module, tiny_mlm_dir, tmp_path):
    sparse_eval = apis.retrieval_evaluation()
    model = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-0.25, fan_out=4, query_prompt=QUERY_PROMPT, max_seq_length=32, device="cpu"
    )
    model.save(str(tmp_path / "model"))
    assert not sparse_eval.needs_remote_code(str(tmp_path / "model"))

    args = sparse_eval.build_parser().parse_args(
        ["--model", str(tmp_path / "model"), "--device", "cpu", "--out", str(tmp_path / "eval.json")]
    )
    loaded = sparse_eval.load_model(args)

    assert isinstance(loaded[-1], head_module.VocabularyPooling)
    assert loaded[-1].get_config_dict() == model[-1].get_config_dict()
    assert torch.equal(
        loaded.encode_query(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False),
        model.encode_query(TEXTS, convert_to_tensor=True, convert_to_sparse_tensor=False),
    )
    (tmp_path / "model" / "custom_head.py").write_text("raise SystemExit\n", encoding="utf-8")
    assert sparse_eval.needs_remote_code(str(tmp_path / "model"))


def test_invalid_fan_out_is_rejected(head_module):
    with pytest.raises(ValueError, match="fan_out"):
        head_module.VocabularyPooling(10, fan_out=11)
    with pytest.raises(ValueError, match="fan_out"):
        head_module.VocabularyPooling(10, fan_out=0)


class _Vocabulary:
    """The two things the vocabulary rules read from a tokenizer."""

    def __init__(self, tokens, special=()):
        self.vocabulary = {token: index for index, token in enumerate(tokens)}
        self.all_special_ids = [self.vocabulary[token] for token in special]

    def get_vocab(self):
        return dict(self.vocabulary)


def test_noise_tokens_are_found_by_their_form(head_module):
    tokens = ["[CLS]", "[PAD]", "▁", "、", "▁!!", "<0x0A>", "ー", "A", "▁東京", "##。", "・・", "東京", "9", "▁ab"]
    tokenizer = _Vocabulary(tokens, special=("[CLS]", "[PAD]"))

    groups = head_module.noise_token_ids(tokenizer)
    wider = head_module.noise_token_ids(tokenizer, single_ascii=True, extra=["東京"])

    assert groups == {
        "special": [0, 1],
        "byte": [5],
        "marker": [2],
        "symbol": [3, 4, 6, 9, 10],
        "single_ascii": [],
        "extra": [],
    }
    assert wider["single_ascii"] == [7, 12] and wider["extra"] == [11]
    with pytest.raises(ValueError, match="vocabulary"):
        head_module.noise_token_ids(tokenizer, extra=["大阪"])


def test_spellings_fold_onto_the_lower_case_word_start_entry(head_module):
    tokens = ["Ġparis", "Paris", "ĠParis", "paris", "Tokyo", "##tokyo", "東京", "▁東京", "[CLS]", "Ġrome"]
    fold = head_module.case_space_fold(_Vocabulary(tokens, special=("[CLS]",)), vocabulary_size=12)

    assert fold.tolist() == [0, 0, 0, 0, 5, 5, 7, 7, 8, 9, 10, 11]
    assert torch.equal(fold[fold], fold)  # every representative stands for itself


def test_masked_tokens_get_no_weight_and_take_no_slot_of_the_fan_out(head_module):
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 12)
    features = {
        "token_embeddings": logits,
        "input_ids": torch.tensor([[5, 6, 7, 8], [5, 6, 7, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
    }
    masked = logits[0].amax(dim=0).topk(2).indices.tolist()  # the entries that would lead the first text
    plain = head_module.VocabularyPooling(12, shift=-1.0, fan_out=3, special_token_ids=[0])
    head = head_module.VocabularyPooling(12, shift=-1.0, fan_out=3, special_token_ids=[0], masked_tokens=masked)

    output = head(dict(features))["sentence_embedding"]
    lowered = logits.clone()
    lowered[:, :, masked] = -1e4
    reference = plain({**features, "token_embeddings": lowered})["sentence_embedding"]

    assert torch.equal(output[:, masked], torch.zeros(2, 2)) and torch.allclose(output, reference)
    assert (output > 0).sum() >= (plain(dict(features))["sentence_embedding"][:, masked] > 0).sum()
    assert head.get_config_dict()["masked_tokens"] == sorted(masked)
    with pytest.raises(ValueError, match="masked_tokens"):
        head_module.VocabularyPooling(12, masked_tokens=[12])


def test_a_folded_head_merges_groups_and_keeps_its_index_when_saved(head_module, tiny_mlm_dir, tmp_path):
    from sentence_transformers.sparse_encoder import SparseEncoder

    plain = head_module.build_vocabulary_encoder(str(tiny_mlm_dir), shift=-1.0, max_seq_length=32, device="cpu")
    folded = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-1.0, fold=True, max_seq_length=32, device="cpu"
    )
    size = folded[-1].vocabulary_size
    # The test vocabulary has neither case nor markers, so nothing folds until an index is given.
    assert torch.equal(folded[-1].fold_index, torch.arange(size)) and plain[-1].fold_index is None
    index = torch.arange(size)
    index[6:12] = 6
    folded[-1].set_fold(index)

    before = plain.encode_document(TEXTS, convert_to_sparse_tensor=False)
    after = folded.encode_document(TEXTS, convert_to_sparse_tensor=False)

    expected = before.clone()
    expected[:, 6] = before[:, 6:12].amax(dim=1)
    expected[:, 7:12] = 0
    assert (before[:, 7:12] > 0).any() and torch.allclose(after, expected, atol=1e-6)

    folded.save_pretrained(str(tmp_path / "model"))
    loaded = SparseEncoder(str(tmp_path / "model"), device="cpu", trust_remote_code=True)
    assert torch.equal(loaded[-1].fold_index, index)
    assert torch.equal(loaded.encode_document(TEXTS, convert_to_sparse_tensor=False), after)
    for bad in (torch.arange(size - 1), torch.full((size,), size), torch.arange(size).roll(1)):
        with pytest.raises(ValueError):
            folded[-1].set_fold(bad)
    with pytest.raises(ValueError, match="fold=True"):
        plain[-1].set_fold(index)
