"""Train a sparse retriever with Sentence Transformers and evaluate it before and after.

Three heads can be trained with the same data, loss and schedule, so that they can be compared:

    --head sae     the latents of an exported SAE as the vocabulary (``muscari.heads.SAEPooling``),
                   frozen unless ``--trainable-sae``
    --head vocab   the tokenizer's vocabulary through the language-model head, pooled over the
                   same content tokens as the SAE head (``--pool-special-tokens`` adds the
                   special tokens), with SPARSEUP's logit shift (``--shift``, ``auto``
                   estimates it) and per-token fan-out (``--fan-out``)
                   (``muscari.heads.VocabularyPooling``)
    --head mlm     Sentence Transformers' ``SpladePooling`` unchanged: every attended token,
                   prompt and special tokens included

The loss is a contrastive loss with in-batch negatives plus a FLOPS regulariser on queries and
documents whose weight rises quadratically from zero. Before and after training the model is
evaluated as ``muscari eval-retriever`` does, whose options are taken here with an ``--eval-`` prefix:
reranking a benchmark (``--eval-benchmark jqara --eval-split dev``), retrieval from MTEB-layout
corpora (``--eval-retrieval``) and inference-time caps (``--eval-caps``).

Training saves a checkpoint every tenth of the steps. Started again with the same ``--out-dir``, the
script reuses the evaluation before training and continues from the last checkpoint.

    python examples/train_retriever --head sae --sae runs/sae \\
        --query-prompt "検索クエリ: " --document-prompt "検索文書: " \\
        --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \\
        --query-column anc --positive-column pos --negative-column neg \\
        --eval-benchmark jqara --eval-split dev --out-dir runs/retriever

Needs the "retrieval" extra. The defaults are a starting point, not tuned values.
"""

from .loss import build_loss, regularizer_weights, uses_teacher
from .model import build_model, noise_dimensions
from .options import build_parser
from .rows import normalise_query, training_rows
from .run import main, run

__all__ = [
    "build_loss",
    "build_model",
    "build_parser",
    "main",
    "noise_dimensions",
    "normalise_query",
    "regularizer_weights",
    "run",
    "training_rows",
    "uses_teacher",
]
