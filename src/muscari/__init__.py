"""Parts for learned sparse retrieval with Sentence Transformers, and SAE training for text encoders.

The top-level names cover SAE training and analysis, which need PyTorch and ``transformers``
only. The retrieval heads (``muscari.heads``), losses (``muscari.training.losses``) and
evaluation (``muscari.evaluation``) need the ``retrieval`` extra.
"""

from .analysis import (
    RerankingExample,
    evaluate_texts,
    latent_statistics,
    mlm_loss_recovered,
    probe_reranking,
    shared_latents,
    token_latents,
)
from .data import TextColumn, is_holdout, iter_texts, repeat_texts
from .devices import resolve_device
from .encoding import EncodedBatch, EncodedText, EncoderActivationSource, shuffled_batches
from .sae import (
    ExportedSAE,
    TopKSAE,
    evaluate_sae,
    geometric_median,
    load_sae,
    normalized_mse,
    save_saelens_sae,
    save_topk_sae,
)
from .sae.trainers import SAELensTrainerConfig, TopKTrainer, TopKTrainerConfig, train_with_saelens

__version__ = "1.0.0rc1"

__all__ = [
    "EncodedBatch",
    "EncodedText",
    "EncoderActivationSource",
    "ExportedSAE",
    "RerankingExample",
    "SAELensTrainerConfig",
    "TextColumn",
    "TopKSAE",
    "TopKTrainer",
    "TopKTrainerConfig",
    "__version__",
    "evaluate_sae",
    "evaluate_texts",
    "geometric_median",
    "is_holdout",
    "iter_texts",
    "latent_statistics",
    "load_sae",
    "mlm_loss_recovered",
    "normalized_mse",
    "probe_reranking",
    "repeat_texts",
    "resolve_device",
    "save_saelens_sae",
    "save_topk_sae",
    "shared_latents",
    "shuffled_batches",
    "token_latents",
    "train_with_saelens",
]
