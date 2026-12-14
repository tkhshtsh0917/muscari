"""Build a ``SparseEncoder`` with ``VocabularyPooling`` on a masked-language-model head."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import Transformer

from ..mlm import rescale_head
from ..prompts import registered_prompts
from .calibration import estimate_energy_center, estimate_shift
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
    probability_threshold: float | None = None,
    temperature: float = 1.0,
    energy: float = 0.0,
    energy_center: float | str = 0.0,
    saturation: str = "log1p",
    capacity: float | None = None,
    capacity_rate: float = 0.25,
    capacity_window: int = 2000,
    seed: int = 42,
    device: str | None = None,
) -> SparseEncoder:
    """A ``SparseEncoder`` with ``VocabularyPooling`` on the masked-language-model head.

    ``head_divisor`` divides the head's projection first (``muscari.heads.rescale_head``).
    ``shift="auto"`` then estimates ``theta`` as the ``shift_quantile`` of the content-token
    logits of ``shift_texts`` (documents, with the document prompt). ``fold`` merges the entries
    that differ in case or word-boundary marker (``case_space_fold``).

    ``probability_threshold`` switches the head to normalised scores (``muscari.heads.scores``);
    ``energy_center="auto"`` then takes the median log-sum-exp of the content tokens of
    ``shift_texts``. ``capacity`` caps the share of texts an entry appears in
    (``muscari.heads.capacity``). ``prompts`` are registered as in ``build_sparse_encoder``:
    ``{"query": ..., "document": ...}``.

    Experimental arguments: ``probability_threshold``, ``temperature``, ``energy``, ``energy_center``,
    ``capacity``, ``capacity_rate`` and ``capacity_window`` are outside the interface promised to stay
    stable from 1.0 and may change in a minor release.

    Raises:
        ValueError: if a shift, ``"auto"`` included, is given with a ``probability_threshold``,
            if ``"auto"`` is asked for without ``shift_texts``, or if a setting of the head is
            out of its range (``VocabularyPooling``). The first two are checked before the model
            is loaded.
    """
    _check_calibration(shift, energy_center, shift_texts, probability_threshold)
    transformer = Transformer(model_name_or_path, transformer_task="fill-mask", max_seq_length=max_seq_length)
    rescale_head(transformer, head_divisor)

    head = VocabularyPooling(
        output_size(transformer),
        fan_out=fan_out,
        include_prompt=include_prompt,
        special_token_ids=[] if keep_special_tokens else None,
        masked_tokens=masked_tokens,
        fold=fold,
        probability_threshold=probability_threshold,
        temperature=temperature,
        energy=energy,
        saturation=saturation,
        capacity=capacity,
        capacity_rate=capacity_rate,
        capacity_window=capacity_window,
    )
    if fold:
        head.set_fold(case_space_fold(transformer.tokenizer, head.embedding_dimension))

    model = SparseEncoder(
        modules=[transformer, head],
        prompts=registered_prompts(prompts),
        similarity_fn_name="dot",
        device=device,
    )

    _calibrate(model, head, shift, energy_center, shift_texts, shift_quantile=shift_quantile, seed=seed)
    return model


def _check_calibration(
    shift: float | str,
    energy_center: float | str,
    texts: Sequence[str] | None,
    probability_threshold: float | None,
) -> None:
    """Refuse a shift next to a probability threshold, which the head could not be loaded with, and "auto" without texts."""
    if probability_threshold is not None and (shift == "auto" or float(shift) != 0):
        raise ValueError("Use either a shift or a probability_threshold, not both.")
    if "auto" in (shift, energy_center) and not texts:
        raise ValueError('shift="auto" and energy_center="auto" need shift_texts.')


def _calibrate(
    model: SparseEncoder,
    head: VocabularyPooling,
    shift: float | str,
    energy_center: float | str,
    texts: Sequence[str] | None,
    *,
    shift_quantile: float,
    seed: int,
) -> None:
    """Set the shift and the energy center, estimating those given as ``"auto"`` from ``texts``.

    Raises:
        ValueError: as ``_check_calibration``.
    """
    _check_calibration(shift, energy_center, texts, head.probability_threshold)

    if shift == "auto":
        assert texts
        head.shift = estimate_shift(model, texts, quantile=shift_quantile, seed=seed)
    else:
        head.shift = float(shift)

    if energy_center == "auto":
        assert texts
        head.energy_center = estimate_energy_center(model, texts)
    else:
        head.energy_center = float(energy_center)
