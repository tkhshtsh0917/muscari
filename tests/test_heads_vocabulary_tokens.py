"""The vocabulary head: noise tokens, folded spellings, masked tokens and saved models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import apis
import pytest
import torch
from tiny import QUERY_PROMPT, module_at

pytest.importorskip("sentence_transformers")

from support_heads_vocabulary import TEXTS

from muscari.heads import VocabularyPooling  # noqa: E402


class _Vocabulary:
    """The two things the vocabulary rules read from a tokenizer."""

    def __init__(self, tokens: Sequence[str], special: Sequence[str] = ()) -> None:
        self.vocabulary = {token: index for index, token in enumerate(tokens)}
        self.all_special_ids = [self.vocabulary[token] for token in special]

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocabulary)


def test_noise_tokens_are_found_by_their_form(head_module: ModuleType) -> None:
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


def test_spellings_fold_onto_the_lower_case_word_start_entry(head_module: ModuleType) -> None:
    tokens = ["Ġparis", "Paris", "ĠParis", "paris", "Tokyo", "##tokyo", "東京", "▁東京", "[CLS]", "Ġrome"]
    fold = head_module.case_space_fold(_Vocabulary(tokens, special=("[CLS]",)), vocabulary_size=12)

    assert fold.tolist() == [0, 0, 0, 0, 5, 5, 7, 7, 8, 9, 10, 11]
    assert torch.equal(fold[fold], fold)  # every representative stands for itself


def test_masked_tokens_get_no_weight_and_take_no_slot_of_the_fan_out(head_module: ModuleType) -> None:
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


def test_a_folded_head_merges_groups_and_keeps_its_index_when_saved(
    head_module: ModuleType, tiny_mlm_dir: Path, tmp_path: Path
) -> None:
    from sentence_transformers.sparse_encoder import SparseEncoder

    plain = head_module.build_vocabulary_encoder(str(tiny_mlm_dir), shift=-1.0, max_seq_length=32, device="cpu")
    folded = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-1.0, fold=True, max_seq_length=32, device="cpu"
    )
    size = folded[-1].embedding_dimension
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
    fold_index = module_at(loaded, -1, VocabularyPooling).fold_index
    assert fold_index is not None and torch.equal(fold_index, index)
    assert torch.equal(loaded.encode_document(TEXTS, convert_to_sparse_tensor=False), after)
    for bad in (torch.arange(size - 1), torch.full((size,), size), torch.arange(size).roll(1)):
        with pytest.raises(ValueError):
            folded[-1].set_fold(bad)
    with pytest.raises(ValueError, match="fold=True"):
        plain[-1].set_fold(index)


def test_a_saved_vocabulary_model_reloads_through_the_evaluation_script(
    head_module: ModuleType, tiny_mlm_dir: Path, tmp_path: Path
) -> None:
    sparse_eval = apis.retrieval_evaluation()
    model = head_module.build_vocabulary_encoder(
        str(tiny_mlm_dir), shift=-0.25, fan_out=4, prompts={"query": QUERY_PROMPT}, max_seq_length=32, device="cpu"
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
    # A Python file in the directory is not run: the head is the installed class, whatever the folder holds.
    (tmp_path / "model" / "custom_head.py").write_text("raise SystemExit\n", encoding="utf-8")
    assert isinstance(sparse_eval.load_model(args)[-1], head_module.VocabularyPooling)
