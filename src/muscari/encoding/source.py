"""Collect token-level hidden states from a frozen encoder, on the fly.

An encoder is small next to a decoder LLM, so activations are recomputed instead of cached:
one billion tokens of 768-dimensional float32 activations would need about 3 TB of disk.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch

from ..devices import resolve_device, synchronize
from .batches import EncodedBatch
from .collection import TextCollector
from .prompting import PromptedEncoding
from .tokenization import ContentTokenizer


class EncoderActivationSource(ContentTokenizer, PromptedEncoding, TextCollector):
    """Runs texts through a frozen encoder and returns the hidden state of each content token.

    Padding, special tokens and (by default) the tokens of the prompt are dropped. What
    remains are the positions that carry the text itself, which is what a SPLADE-style head
    pools over.

    Args:
        model: a Hugging Face encoder (``AutoModel``). It is moved to ``device``, put in eval
            mode and frozen.
        tokenizer: its tokenizer. A fast tokenizer gives exact prompt masking through character
            offsets; a slow one falls back to counting the tokens of the prompt alone.
        max_seq_length: truncation length in tokens, special tokens included.
        text_batch_size: number of texts per forward pass.
        layer: ``None`` uses ``last_hidden_state``, the tensor Sentence Transformers exposes as
            ``token_embeddings``. An integer indexes ``hidden_states`` instead (0 is the
            embedding output).
        include_prompt: keep the tokens that lie entirely inside the prompt, as Sentence
            Transformers' ``Pooling(include_prompt=True)`` does; by default they are dropped.
        prompts: named prompts, the text prepended to an input, as in Sentence Transformers:
            ``encode_batch(texts, prompt_name="query")`` prepends ``prompts["query"]``. For
            texts that arrive as ``(kind, text)`` a kind that is a name here takes its prompt,
            and any other kind is itself the prompt. With ``{"query": "", "document": ""}``
            an encoder without prompts still gets its statistics split into queries and
            documents.
        device: ``"auto"``, a device string or a ``torch.device``.
        amp_dtype: run the encoder under autocast with this dtype, for example
            ``torch.bfloat16`` on CUDA. Activations are always returned as float32.

    Attributes:
        d_in: hidden size of the encoder, the input width of the SAE.
        texts_seen: number of texts encoded so far.
        tokens_seen: number of content-token activations returned so far.
        tokens_by_kind: the same count split by the kind of the text (its prompt or label).
        encode_seconds: wall-clock time spent tokenizing and running the encoder.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_seq_length: int = 1024,
        text_batch_size: int = 64,
        layer: int | None = None,
        include_prompt: bool = False,
        prompts: Mapping[str, str] | None = None,
        device: str | torch.device = "auto",
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        if max_seq_length < 1 or text_batch_size < 1:
            raise ValueError("max_seq_length and text_batch_size must be positive.")

        self.device = resolve_device(device)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.d_in = int(model.config.hidden_size)

        self.max_seq_length = max_seq_length
        self.text_batch_size = text_batch_size
        self.layer = layer
        self.include_prompt = include_prompt
        self.prompts = dict(prompts or {})
        self.amp_dtype = amp_dtype

        self.reset_counters()
        self._prompt_token_counts: dict[str, int] = {}

    def reset_counters(self) -> None:
        """Start the usage counters again from zero."""
        self.texts_seen = 0
        self.tokens_seen = 0
        self.tokens_by_kind: dict[str, int] = defaultdict(int)
        self.encode_seconds = 0.0

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        **kwargs: Any,
    ) -> EncoderActivationSource:
        """Load the encoder and tokenizer with ``AutoModel`` and ``AutoTokenizer``.

        ``kwargs`` are the constructor arguments other than ``model`` and ``tokenizer``.
        """
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)
        model = AutoModel.from_pretrained(model_name_or_path, revision=revision)
        return cls(model, tokenizer, **kwargs)

    @torch.no_grad()
    def encode_texts(self, kinds: list[str], texts: list[str]) -> EncodedBatch:
        """Encode one batch and return its content-token activations.

        ``kinds`` holds, for each text, the name of a prompt in ``prompts`` or the prompt
        itself, so that one batch can mix queries and documents; ``encode_batch`` is the
        simpler call for texts that share a prompt. A text may contribute zero rows, for
        example when it is empty.

        Raises:
            ValueError: if ``kinds`` and ``texts`` differ in length.
        """
        return self._encode(kinds, [self.prompts.get(kind, kind) for kind in kinds], texts)

    @torch.no_grad()
    def _encode(self, kinds: list[str], prompts: list[str], texts: list[str]) -> EncodedBatch:
        """``encode_texts`` with the prompt of each text already resolved; ``kinds`` name the counters."""
        started = time.perf_counter()
        encoding, mask = self._tokenize(prompts, texts)

        hidden = self._hidden_states(encoding)
        attention = encoding["attention_mask"].to(self.device)
        batch = EncodedBatch(
            activations=hidden[mask.to(self.device)],
            tokens_per_text=mask.sum(dim=1),
            token_ids=encoding["input_ids"][mask],
            hidden_sums=(hidden * attention.unsqueeze(-1)).sum(dim=1),
            attended=encoding["attention_mask"].sum(dim=1),
        )
        synchronize(self.device)

        self._count(kinds, batch, time.perf_counter() - started)
        return batch

    def _hidden_states(self, encoding: Any) -> torch.Tensor:
        """Float32 ``(batch, seq, d_in)`` states of the chosen layer."""
        autocast = (
            torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
            if self.amp_dtype is not None
            else nullcontext()
        )

        with autocast:
            output = self.model(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
                output_hidden_states=self.layer is not None,
            )

        hidden = output.last_hidden_state if self.layer is None else output.hidden_states[self.layer]
        return hidden.float()

    def _count(self, kinds: list[str], batch: EncodedBatch, seconds: float) -> None:
        self.texts_seen += len(kinds)
        self.tokens_seen += batch.activations.shape[0]
        self.encode_seconds += seconds

        for kind, count in zip(kinds, batch.tokens_per_text.tolist(), strict=True):
            self.tokens_by_kind[kind] += count
