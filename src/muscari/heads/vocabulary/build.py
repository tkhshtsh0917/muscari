"""Build a ``SparseEncoder`` with ``VocabularyPooling`` on a masked-language-model head."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import Transformer

from ..mlm import rescale_head
from ..prompts import registered_prompts
from .calibration import estimate_shift
from .pooling import VocabularyPooling
from .tokens import case_space_fold


def output_size(transformer: Transformer) -> int:
    """Width of the logits of a fill-mask ``Transformer``; the vocabulary may be padded."""
    head = transformer.auto_model.get_output_embeddings()
    return int(head.out_features if hasattr(head, "out_features") else head.weight.shape[0])


def build_vocabulary_encoder(
    model_name_or_path: str,
    *,
    shift: float | str = 0.0,
    fan_out: int | None = None,
    include_prompt: bool = False,
    keep_special_tokens: bool = False,
    prompts: Mapping[str, str | None] | None = None,
    max_seq_length: int | None = None,
    shift_texts: Sequence[str] | None = None,
    shift_quantile: float = 0.999,
    head_divisor: float = 1.0,
    masked_tokens: Sequence[int] | None = None,
    fold: bool = False,
    saturation: str = "log1p",
    seed: int = 42,
    device: str | None = None,
) -> SparseEncoder:
    """A ``SparseEncoder`` with ``VocabularyPooling`` on the masked-language-model head.

    ``head_divisor`` divides the head's projection first (``muscari.heads.rescale_head``).
    ``shift="auto"`` then estimates ``theta`` as the ``shift_quantile`` of the content-token
    logits of ``shift_texts`` (documents, with the document prompt). ``fold`` merges the entries
    that differ in case or word-boundary marker (``case_space_fold``).

    ``prompts`` are registered as in ``build_sparse_encoder``: ``{"query": ..., "document": ...}``.

    Raises:
        ValueError: if ``shift="auto"`` is asked for without ``shift_texts``, which is checked before
            the model is loaded, or if a setting of the head is out of its range (``VocabularyPooling``).
    """
    if shift == "auto" and not shift_texts:
        raise ValueError('shift="auto" needs shift_texts.')

    transformer = Transformer(model_name_or_path, transformer_task="fill-mask", max_seq_length=max_seq_length)
    rescale_head(transformer, head_divisor)

    head = VocabularyPooling(
        output_size(transformer),
        fan_out=fan_out,
        include_prompt=include_prompt,
        special_token_ids=[] if keep_special_tokens else None,
        masked_tokens=masked_tokens,
        fold=fold,
        saturation=saturation,
    )
    if fold:
        head.set_fold(case_space_fold(transformer.tokenizer, head.embedding_dimension))

    model = SparseEncoder(
        modules=[transformer, head],
        prompts=registered_prompts(prompts),
        similarity_fn_name="dot",
        device=device,
    )

    if shift == "auto":
        assert shift_texts
        head.shift = estimate_shift(model, shift_texts, quantile=shift_quantile, seed=seed)
    else:
        head.shift = float(shift)

    return model
