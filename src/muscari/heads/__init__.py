"""Heads that turn an encoder's token states into a sparse vector, as Sentence Transformers modules.

``SAEPooling`` uses the latents of an exported SAE as the dimensions, ``VocabularyPooling`` the
tokenizer's vocabulary through the language-model head. Both pool the same tokens, so a model
built with one differs from a model built with the other in its dictionary only.
``DecoderTransformer`` reads the states of an inner layer of a decoder language model, for an
SAE that was trained there. ``combine_encoders`` and ``build_asymmetric_sae_encoder`` give
queries a smaller encoder than documents.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from .capacity import TermCapacity
from .decoder import DecoderTransformer, bidirectional_mask
from .mlm import graft_head, head_norms, rescale_head, suppress_tokens
from .routes import combine_encoders, head_of, is_asymmetric, route_modules
from .sae import (
    ACTIVATIONS,
    SATURATIONS,
    SAEPooling,
    build_asymmetric_sae_encoder,
    build_sparse_encoder,
    fit_state_map,
    stitched_query_head,
)
from .scores import token_energy, token_scores
from .vectors import keyed_weights
from .vocabulary import (
    VocabularyPooling,
    build_vocabulary_encoder,
    case_space_fold,
    estimate_energy_center,
    estimate_shift,
    noise_token_ids,
    output_size,
    sample_content_logits,
)

__all__ = [
    "ACTIVATIONS",
    "SATURATIONS",
    "DecoderTransformer",
    "bidirectional_mask",
    "SAEPooling",
    "TermCapacity",
    "VocabularyPooling",
    "build_asymmetric_sae_encoder",
    "build_sparse_encoder",
    "combine_encoders",
    "fit_state_map",
    "head_of",
    "is_asymmetric",
    "keyed_weights",
    "route_modules",
    "stitched_query_head",
    "build_vocabulary_encoder",
    "case_space_fold",
    "estimate_energy_center",
    "estimate_shift",
    "graft_head",
    "head_norms",
    "noise_token_ids",
    "output_size",
    "rescale_head",
    "sample_content_logits",
    "suppress_tokens",
    "token_energy",
    "token_scores",
]
