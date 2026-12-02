"""The SAE head: an exported SAE's encoder as the head of a Sentence Transformers sparse encoder.

Requires the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""

from .asymmetric import build_asymmetric_sae_encoder
from .build import build_sparse_encoder
from .pooling import ACTIVATIONS, SATURATIONS, SAEPooling
from .stitching import fit_state_map, stitched_query_head

__all__ = [
    "ACTIVATIONS",
    "SATURATIONS",
    "SAEPooling",
    "build_asymmetric_sae_encoder",
    "build_sparse_encoder",
    "fit_state_map",
    "stitched_query_head",
]
