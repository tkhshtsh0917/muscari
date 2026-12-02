"""Wrap the weights of a Top-K SAE trained elsewhere in muscari's format, to evaluate or use it here.

The source is one file with the four tensors of an SAE in the shapes of muscari's format:

    encoder.weight (num_latents, d_in)   encoder.bias (num_latents,)
    decoder.weight (d_in, num_latents)   decoder.bias (d_in,)

``mahiyama/modernbert-ja-310m-sae`` documents this layout, with these names, on its model card.
``--layout qwen-scope`` reads the names of the Qwen-Scope SAEs instead (``W_enc``, ``b_enc``,
``W_dec``, ``b_dec``, one file per layer). Their cards compute ``residual @ W_enc.T + b_enc``
without subtracting ``b_dec``, which is muscari's convention, so no folding is needed; their
``layerN`` is the output of block ``N``, which is ``--layer N+1`` here (an index into
``hidden_states``). A ``.pt`` file is read with ``torch.load(weights_only=True)``, which
refuses anything but tensors and plain containers. Check the licence and the terms of use of
a published SAE before building on it. muscari stores
``encoder.bias`` with the decoder bias already subtracted (``b_enc - W_enc @ b_dec``); if the
source keeps the raw ``b_enc`` and subtracts ``b_dec`` from the input instead, pass
``--fold-decoder-bias``. Which one a file uses can be checked by evaluating both: the right one
reconstructs far better (``muscari eval-sae``).

    muscari import-sae --weights sae.safetensors --k 16 \\
        --base-model sbintuitions/modernbert-ja-310m --max-seq-length 512 \\
        --column "anc:query=検索クエリ: " --column "pos:document=検索文書: " --out runs/imported

The recorded columns and prompts only tell ``eval-sae`` and ``probe-sae`` how to read texts;
use the ones the SAE was trained with when they are known. The source is named in the config
by its file name only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from ..data import TextColumn
from .format import save_sae

NAMES = ("encoder.weight", "encoder.bias", "decoder.weight", "decoder.bias")
# Names in the source file, in the order of NAMES.
LAYOUTS = {"muscari": NAMES, "qwen-scope": ("W_enc", "b_enc", "W_dec", "b_dec")}


def _read_tensors(weights: str | Path, layout: str) -> dict[str, torch.Tensor]:
    """The four tensors of the source under muscari's names."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {sorted(LAYOUTS)}, not {layout!r}.")

    if Path(weights).suffix == ".safetensors":
        source_tensors = load_file(str(weights))
    else:
        source_tensors = torch.load(str(weights), map_location="cpu", weights_only=True)

    if missing := [name for name in LAYOUTS[layout] if name not in source_tensors]:
        raise ValueError(f"The file has no {missing}; it has {sorted(source_tensors)}.")

    return {ours: source_tensors[theirs] for ours, theirs in zip(NAMES, LAYOUTS[layout], strict=True)}


def import_sae(
    weights: str | Path,
    out_dir: str | Path,
    *,
    k: int,
    base_model: str,
    max_seq_length: int,
    columns: Sequence[TextColumn] = (),
    layer: str | int = "last_hidden_state",
    layout: str = "muscari",
    fold_decoder_bias: bool = False,
    normalize_inputs: bool = False,
    source: str | None = None,
) -> Path:
    """Write ``out_dir`` in muscari's format from a safetensors or ``.pt`` file of an SAE.

    ``layout`` names the tensors of the source (see ``LAYOUTS``). ``layer`` is
    ``"last_hidden_state"`` or an index into the model's ``hidden_states``.

    ``normalize_inputs`` records that the SAE was trained on activations scaled to unit length,
    so that every use of it scales its input the same way.

    Raises:
        ValueError: if the layout is unknown, a tensor is missing, ``k`` is out of range or the
            shapes disagree.
    """
    tensors = _read_tensors(weights, layout)
    encoder_weight = tensors["encoder.weight"].float()
    encoder_bias = tensors["encoder.bias"].float()
    decoder_bias = tensors["decoder.bias"].float()

    if not 0 < k <= encoder_weight.shape[0]:
        raise ValueError(f"k must be between 1 and {encoder_weight.shape[0]}.")
    if fold_decoder_bias:
        encoder_bias = encoder_bias - encoder_weight @ decoder_bias

    config: dict[str, Any] = {
        "k": k,
        "base_model": base_model,
        "layer": int(layer) if str(layer).isdigit() else layer,
        "max_seq_length": max_seq_length,
        "imported_from": source or Path(weights).name,
        "decoder_bias_folded_on_import": fold_decoder_bias,
    }
    if normalize_inputs:
        config["normalize_inputs"] = True
    if columns:
        config["columns"] = {column.name: column.prompt for column in columns}
        config["labels"] = {column.name: column.label for column in columns if column.label}

    return save_sae(
        out_dir,
        encoder_weight=encoder_weight,
        encoder_bias=encoder_bias,
        decoder_weight=tensors["decoder.weight"].float(),
        decoder_bias=decoder_bias,
        config=config,
    )
