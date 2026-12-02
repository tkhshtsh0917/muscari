"""A vocabulary head that pools the same tokens as the SAE head, for a controlled comparison.

SPLADE turns the logits of the masked-language-model head into a sparse vector:
``w_j = max_i log(1 + ReLU(L_ij))`` over the tokens ``i`` of a text, for every vocabulary entry
``j``. Two changes from SPARSEUP (Formal, Erbacher and Rulli, arXiv 2611.09680) make the start
of training sparser: a logit shift, ``ReLU(L_ij - theta)`` with ``theta`` near the 99.9th
percentile of the logits, and a per-position fan-out that keeps only the ``f`` largest shifted
logits of each token. SPARSEUP reports ``theta = 15`` for ModernBERT and ``f = 12``.

This module applies both to the logits of the content tokens only, chosen exactly as
``muscari.heads.SAEPooling`` chooses them (no framing tokens, no prompt tokens), so that a
vocabulary head and an SAE head differ in their dictionary and in nothing else. With
``shift=0``, no fan-out, ``special_token_ids=[]`` and ``include_prompt=True`` it equals
Sentence Transformers' ``SpladePooling("max")``.

How this relates to the model its authors released (``Linkup-Platform/linkup-sparseup-embed-v1``,
whose code was read, not run): that model multiplies the activations by a mask of each token's
``f`` largest, so, as here, the gradient reaches the kept logits only and the selection is not
differentiated. It pools every attended token except those of the prompt, special tokens
included; this module leaves the special tokens out by default, to match the SAE head, and
pools them with ``special_token_ids=[]``. It also merges vocabulary entries that differ in case
or word boundary, which this module does with ``fold``. ``theta`` is estimated here from a random
sample of the content-token logits of a few hundred documents; the paper says a small sample
of the collection and does not say which positions it counts.
"""

from .build import build_vocabulary_encoder, output_size
from .calibration import estimate_energy_center, estimate_shift, sample_content_logits
from .pooling import VocabularyPooling
from .tokens import case_space_fold, noise_token_ids, split_marker

__all__ = [
    "VocabularyPooling",
    "build_vocabulary_encoder",
    "case_space_fold",
    "estimate_energy_center",
    "estimate_shift",
    "noise_token_ids",
    "output_size",
    "sample_content_logits",
    "split_marker",
]
