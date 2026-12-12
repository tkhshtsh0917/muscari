"""A tiny offline encoder and synthetic retrieval rows shared by the tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, TypeVar

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertForMaskedLM, BertModel, PreTrainedTokenizerFast

from muscari import TextColumn

if TYPE_CHECKING:
    from muscari import ExportedSAE


QUERY_PROMPT = "検索クエリ: "
DOCUMENT_PROMPT = "検索文書: "
WORDS = "東京 名古屋 求人 検索 営業 開発 経理 給与 勤務 経験 資格 正社員 派遣 在宅 残業 休日".split()
COLUMNS = [
    TextColumn("anc", QUERY_PROMPT),
    TextColumn("pos", DOCUMENT_PROMPT),
    TextColumn("neg", DOCUMENT_PROMPT),
]
HIDDEN_SIZE = 32
MAX_POSITIONS = 64


class Row(TypedDict):
    """A row of a retrieval dataset: a query, a positive and its negatives."""

    anc: str
    pos: str
    neg: list[str]


def make_rows(n: int, seed: int = 42) -> list[Row]:
    """Rows shaped like a retrieval dataset: a query, a positive and a list of negatives."""
    generator = torch.Generator().manual_seed(seed)

    def sentence(length: int) -> str:
        ids = torch.randint(len(WORDS), (length,), generator=generator)
        return " ".join(WORDS[int(i)] for i in ids)

    return [{"anc": sentence(4), "pos": sentence(12), "neg": [sentence(10), sentence(14)]} for _ in range(n)]


def perfect_sae(directory: Path, d_in: int = HIDDEN_SIZE) -> ExportedSAE:
    """An exported SAE that reconstructs exactly: latent i carries ReLU(x_i), latent d + i ReLU(-x_i)."""
    from muscari import load_sae
    from muscari.sae import save_sae

    identity = torch.eye(d_in)
    return load_sae(
        save_sae(
            directory,
            encoder_weight=torch.cat([identity, -identity]),
            encoder_bias=torch.zeros(2 * d_in),
            decoder_weight=torch.cat([identity, -identity], dim=1),
            decoder_bias=torch.zeros(d_in),
            config={"k": d_in},
        )
    )


ModuleT = TypeVar("ModuleT", bound=torch.nn.Module)


def module_at(model: torch.nn.Sequential, index: int, kind: type[ModuleT]) -> ModuleT:
    """The module of ``model`` at ``index``; the test fails if it is not a ``kind``."""
    module = model[index]
    assert isinstance(module, kind)
    return module


def grad_of(tensor: torch.Tensor) -> torch.Tensor:
    """The gradient of ``tensor`` after a backward pass; the test fails if there is none."""
    assert tensor.grad is not None
    return tensor.grad


def write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def build_tiny_encoder(
    path: Path,
    *,
    with_head: bool = False,
    hidden_size: int = HIDDEN_SIZE,
    seed: int = 42,
    spaces_in_words: bool = False,
) -> Path:
    """Save a 2-layer random BERT and a word-level tokenizer; each prompt is one token.

    With ``with_head`` the checkpoint keeps a language-model head and the tokenizer a mask token.
    ``hidden_size`` and ``seed`` give a second encoder with the same tokenizer. With
    ``spaces_in_words`` the tokenizer writes a space into the word after it, as SentencePiece
    does: a prompt on its own then ends in a token for its space, which a text takes into its
    first word.
    """
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + (["[MASK]"] if with_head else [])
    prompt_words = QUERY_PROMPT.split() + DOCUMENT_PROMPT.split()
    words = sorted(set(WORDS + prompt_words))
    words += ["▁", *(f"▁{word}" for word in words)] if spaces_in_words else []
    vocab = {token: index for index, token in enumerate(specials + words)}

    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = (
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never")
        if spaces_in_words
        else pre_tokenizers.WhitespaceSplit()
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]" if with_head else None,
    )

    torch.manual_seed(seed)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=MAX_POSITIONS,
    )
    if with_head:
        model = BertForMaskedLM(config)
        # A random head predicts almost uniformly whatever it reads. Sharper logits make its loss
        # depend on the hidden states, as the loss of a trained head does.
        model.cls.predictions.transform.LayerNorm.weight.data.mul_(8.0)
        model.save_pretrained(path)
    else:
        BertModel(config).save_pretrained(path)
    fast.save_pretrained(path)
    return path


def build_tiny_decoder(path: Path, *, layers: int = 4) -> Path:
    """Save a random Llama-type decoder with the word-level tokenizer; there is no language-model head."""
    from transformers import LlamaConfig, LlamaModel

    specials = ["<pad>", "<unk>", "<s>"]
    vocab = {token: index for index, token in enumerate(specials + sorted(set(WORDS)))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", vocab["<s>"])])
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>", bos_token="<s>")

    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=HIDDEN_SIZE,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=MAX_POSITIONS,
        pad_token_id=vocab["<pad>"],
        bos_token_id=vocab["<s>"],
    )
    LlamaModel(config).save_pretrained(path)
    fast.save_pretrained(path)
    return path
