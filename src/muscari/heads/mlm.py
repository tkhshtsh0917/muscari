"""Changes to a masked-language-model head that are made once, before or after sparse training.

SPLADE-type models read their weights off the language-model head, so the scale and the bias of
that head decide how dense and how large the vectors are when training starts.

- ``rescale_head`` divides the head's projection by a constant (Jang et al., "Rescaling
  MLM-Head for Neural Sparse Retrieval", arXiv 2606.18811). They report that encoders whose
  projection rows are long (RoBERTa, ModernBERT, Ettin: mean row norm 2.6 to 3.6, against 1.4
  for BERT) degrade or collapse with a standard SPLADE recipe and recover with a divisor of 2
  to 16. The best divisor differs by encoder and the paper gives no rule for choosing it; no
  code was released. ``head_norms`` measures the statistic of its Table 1.
- ``graft_head`` puts the language-model head of one checkpoint on the encoder of another with
  the same architecture, typically a contrastively trained encoder that was saved without its
  head. SPARSEUP (arXiv 2611.09680) grafts ModernBERT's head onto a retrieval encoder this way
  and keeps the projection tied to that encoder's embeddings.
- ``suppress_tokens`` writes a large negative bias for chosen vocabulary entries, which removes
  them from every vector without an extra module. The model cards of the Shizuku vocabulary
  models describe this as the last step of their noise-token handling.

The functions take a ``transformers`` masked-language model, a Sentence Transformers
``Transformer`` module that holds one, or a ``SparseEncoder`` whose first module does.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn


def language_model(model: Any) -> Any:
    """The ``transformers`` model inside ``model``, which must have a language-model head.

    Raises:
        ValueError: if no output projection is found.
    """
    if not hasattr(model, "get_output_embeddings") and hasattr(model, "__getitem__"):
        model = model[0]  # a SparseEncoder
    inner = getattr(model, "auto_model", model)  # a Sentence Transformers Transformer
    if not hasattr(inner, "get_output_embeddings") or inner.get_output_embeddings() is None:
        raise ValueError("The model has no language-model head; load it as a masked-language model.")
    return inner


def is_tied(model: Any) -> bool:
    """Whether the head's projection is the same tensor as the input embeddings."""
    inner = language_model(model)
    embeddings = inner.get_input_embeddings()
    return embeddings is not None and inner.get_output_embeddings().weight is embeddings.weight


@torch.no_grad()
def head_norms(model: Any) -> dict[str, float | bool]:
    """Mean and maximum L2 norm of the rows of the head's projection, one row per vocabulary entry."""
    inner = language_model(model)
    norms = inner.get_output_embeddings().weight.float().norm(dim=1)
    return {"mean_row_norm": float(norms.mean()), "max_row_norm": float(norms.max()), "tied": is_tied(inner)}


@torch.no_grad()
def rescale_head(model: Any, divisor: float) -> None:
    """Divide the head's projection matrix by ``divisor`` in place; 1 changes nothing.

    The bias and the head's transform are left as they are: the paper names the projection
    matrix only. When the projection is tied to the input embeddings the shared matrix is
    divided once and stays shared, as the paper does. The input embeddings then shrink too. An
    encoder that normalises them before anything is added (ModernBERT) is unaffected; in one
    that first adds position embeddings (BERT, RoBERTa) their balance shifts.

    Raises:
        ValueError: if ``divisor`` is not positive.
    """
    if divisor <= 0:
        raise ValueError("The divisor must be positive.")
    language_model(model).get_output_embeddings().weight.div_(divisor)


def graft_head(backbone: str | Path, head_source: str | Path, **kwargs: Any) -> Any:
    """A masked-language model with the encoder weights of ``backbone`` and the head of ``head_source``.

    Both must share the architecture and the vocabulary. The head's transform and bias come
    from ``head_source``. A projection that ``head_source`` ties to its input embeddings is tied
    to the embeddings of ``backbone`` in the result; an untied projection is kept as it is.
    ``kwargs`` go to both ``from_pretrained`` calls.

    The head was trained on the hidden states of ``head_source``, not on those of ``backbone``,
    so its logits may sit elsewhere: measure them again (``muscari.evaluation.diagnostics.logit_report``)
    before choosing a shift.

    Raises:
        ValueError: if the encoder weights of the two checkpoints do not have the same names and shapes.
    """
    from transformers import AutoModel, AutoModelForMaskedLM

    donor = AutoModelForMaskedLM.from_pretrained(str(head_source), **kwargs)
    body = AutoModel.from_pretrained(str(backbone), **kwargs)
    encoder: nn.Module = donor.base_model

    # A checkpoint saved without a head may carry a pooler, which a masked-language model drops.
    given = {name: tensor for name, tensor in body.state_dict().items() if not name.startswith("pooler.")}
    if different := _different_tensors(encoder.state_dict(), given):
        raise ValueError(f"The encoders differ in {len(different)} tensors, for example {different[:3]}.")

    encoder.load_state_dict(given)
    return donor


def _different_tensors(wanted: dict[str, torch.Tensor], given: dict[str, torch.Tensor]) -> list[str]:
    """Names that only one state dict has, or that the two have in different shapes."""
    return sorted(
        name
        for name in wanted.keys() | given.keys()
        if name not in wanted or name not in given or wanted[name].shape != given[name].shape
    )


@torch.no_grad()
def suppress_tokens(model: Any, token_ids: Sequence[int], value: float = -1e4) -> None:
    """Set the head's bias to ``value`` for ``token_ids``, so that their logits are never positive.

    ``-1e4`` instead of minus infinity keeps half-precision arithmetic finite.

    Raises:
        ValueError: if the head has no bias.
    """
    projection = language_model(model).get_output_embeddings()
    bias = getattr(projection, "bias", None)
    if bias is None:
        raise ValueError("The head's projection has no bias to write to.")

    bias[torch.tensor(sorted({int(token) for token in token_ids}), dtype=torch.long, device=bias.device)] = value
