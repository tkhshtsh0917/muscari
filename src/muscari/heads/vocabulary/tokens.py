"""Vocabulary entries by their form: word-boundary markers, noise entries, and case-and-space groups."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

import torch

BYTE_FALLBACK = re.compile(r"<0x[0-9A-Fa-f]{2}>")
WORD_START_MARKERS = ("\u2581", "\u0120")  # SentencePiece and byte-level BPE
CONTINUATION_MARKER = "##"  # WordPiece


def split_marker(token: str) -> tuple[bool | None, str]:
    """``(starts a word, text)`` of a vocabulary entry; ``None`` when the entry carries no marker."""
    if token.startswith(WORD_START_MARKERS):
        return True, token[1:]
    if token.startswith(CONTINUATION_MARKER):
        return False, token[len(CONTINUATION_MARKER) :]
    return None, token


def noise_token_ids(tokenizer: Any, *, single_ascii: bool = False, extra: Sequence[str] = ()) -> dict[str, list[int]]:
    """Vocabulary entries that carry no content, by kind, found by their form.

    - ``special``: the tokenizer's special tokens.
    - ``byte``: byte fallbacks written ``<0xHH>``.
    - ``marker``: a word-boundary marker with nothing after it.
    - ``symbol``: entries whose text, without the marker, consists only of punctuation,
      symbols, separators, marks, control characters and modifier letters (Unicode categories
      P, S, Z, M, C and Lm). Repeated signs and the long-vowel mark fall in here.
    - ``single_ascii``: one ASCII letter or digit; only with ``single_ascii=True``.
    - ``extra``: the tokens named in ``extra``.

    These are the rules the model card of ``mahiyama/splade-ja-310m`` lists for the entries it
    suppresses; the card also includes single ASCII characters, a list of decorative signs
    (covered by ``symbol`` here) and words of its corpus added by hand, which is what ``extra``
    is for. Look at the result before using it: a rule on form cannot tell that a sign matters
    in a domain.

    Raises:
        ValueError: if a token of ``extra`` is not in the vocabulary.
    """
    vocabulary: dict[str, int] = tokenizer.get_vocab()
    special = {int(index) for index in tokenizer.all_special_ids}
    groups: dict[str, list[int]] = {name: [] for name in ("byte", "marker", "symbol", "single_ascii")}

    for token, index in vocabulary.items():
        if index not in special and (kind := _noise_kind(token, single_ascii)) is not None:
            groups[kind].append(index)

    if missing := [token for token in extra if token not in vocabulary]:
        raise ValueError(f"Not in the vocabulary: {missing}.")

    groups = {"special": sorted(special), **groups, "extra": [vocabulary[token] for token in extra]}
    return {name: sorted(indices) for name, indices in groups.items()}


def _noise_kind(token: str, single_ascii: bool) -> str | None:
    """Which kind of noise entry ``token`` is by its form, or ``None`` for an entry with content."""
    _, text = split_marker(token)

    if BYTE_FALLBACK.fullmatch(token):
        return "byte"
    if not text:
        return "marker"
    if all(unicodedata.category(c)[0] in "PSZMC" or unicodedata.category(c) == "Lm" for c in text):
        return "symbol"
    if single_ascii and len(text) == 1 and text.isascii() and text.isalnum():
        return "single_ascii"

    return None


def case_space_fold(tokenizer: Any, vocabulary_size: int | None = None) -> torch.Tensor:
    """For every vocabulary entry, the entry that stands for its group of spellings.

    Entries whose text is equal after lower-casing and removing the word-boundary marker form a
    group. The group is represented by its lower-case entry that starts a word if there is one,
    otherwise by its lower-case entry without a marker, otherwise by its lowest id. This follows
    the description in the SPARSEUP paper (arXiv 2611.09680), where it takes ModernBERT's
    vocabulary from about 50,000 entries to about 34,000 and is reported to add about 1.5 points
    of nDCG@10 on BEIR-13. Special tokens and ids beyond the tokenizer's vocabulary stand for
    themselves. A script without case and a vocabulary without boundary markers fold nothing.
    """
    vocabulary: dict[str, int] = tokenizer.get_vocab()
    size = max(vocabulary.values()) + 1 if vocabulary_size is None else vocabulary_size
    special = {int(index) for index in tokenizer.all_special_ids}
    groups: dict[str, list[tuple[int, int]]] = {}

    for token, index in vocabulary.items():
        if index in special or index >= size:
            continue

        starts_word, text = split_marker(token)
        lower = text.lower()
        # Lower numbers are preferred: lower case first, then word start, no marker, continuation.
        rank = (0 if text == lower else 3) + {True: 0, None: 1, False: 2}[starts_word]
        groups.setdefault(lower, []).append((rank, index))

    fold = torch.arange(size)
    for members in groups.values():
        representative = min(members)[1]
        for _, index in members:
            fold[index] = representative

    return fold
