"""``muscari eval-retriever``: rerank candidates, retrieve from a corpus, and cap the vectors.

Any Sentence Transformers ``SparseEncoder`` can be evaluated: a model trained with
``examples/train_retriever``, an untrained SAE head (``--sae``), or a published sparse retriever.

Reranking ranks each query's own candidates (JQaRA: 100 per query) by the dot product of the
sparse vectors. Retrieval ranks a whole corpus in the MTEB layout (configurations ``corpus``,
``queries`` and ``qrels``) and keeps the best ``--top-k`` documents per query while the corpus
is streamed through the encoder in chunks.

Every metric is reported for each pair of inference-time caps in ``--caps``: ``full`` keeps the
vectors as they are, ``64/400`` keeps the 64 largest weights of a query and the 400 largest of a
document. Each result also carries the per-query values, keyed by query id, so that two runs can
be compared on the same queries (``muscari compare-runs``).

    muscari eval-retriever --model runs/retriever/model \\
        --benchmark jqara --split test --retrieval mteb/MIRACLJaRetrievalLite \\
        --caps full 64/256 64/128 64/64 --out runs/retriever/eval.json

Published models whose modules are not part of Sentence Transformers need
``--trust-remote-code``, which runs code from the model repository; read that code first.
A local directory written by this project loads without it. Needs the "retrieval" extra.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sentence_transformers.sparse_encoder import SparseEncoder

from ..data import public_name
from ..evaluation.models import load_model
from ..evaluation.options import add_evaluation_arguments, evaluate_from_args
from ..evaluation.plan import summary
from .options import command_parser


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser("eval-retriever", "Rerank and retrieve with a sparse encoder, under caps.")

    group = parser.add_argument_group("encoder")
    group.add_argument("--model", help="SparseEncoder directory or Hub id; with --sae: the base encoder")
    group.add_argument("--sae", help="directory of an exported SAE, evaluated as an untrained SAE head")
    group.add_argument("--trust-remote-code", action="store_true", help="run code from the model repository")
    group.add_argument("--query-prompt", help="prompt for queries; default: the model's own")
    group.add_argument("--document-prompt", help="prompt for documents; default: the model's own")
    group.add_argument("--max-seq-length", type=int, help="default: the model's own")
    group.add_argument("--device", help="default: chosen by Sentence Transformers")
    group.add_argument("--seed", type=int, default=42, help="seed for query samples and tie-breaking")
    group.add_argument("--out", required=True, help="JSON file for the results")

    add_evaluation_arguments(parser)
    return parser


def model_from_args(args: argparse.Namespace) -> SparseEncoder:
    """The encoder the options of ``eval-retriever`` describe."""
    try:
        return load_model(
            args.model,
            sae=args.sae,
            query_prompt=args.query_prompt,
            document_prompt=args.document_prompt,
            max_seq_length=args.max_seq_length,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
        )
    except ValueError as error:
        raise SystemExit(f"{error} (--model, --sae)") from error


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``eval-retriever``, write every result to ``--out`` and print the averages."""
    model = model_from_args(args)
    result: dict[str, Any] = {
        "model": public_name(args.model) if args.model else None,
        "sae": public_name(args.sae) if args.sae else None,
        "max_seq_length": model.max_seq_length,
        "seed": args.seed,
    }

    result |= evaluate_from_args(model, args, seed=args.seed)
    if "reranking" not in result and "retrieval" not in result:
        raise SystemExit("Nothing to evaluate: give --benchmark, --files or --retrieval.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary(result), ensure_ascii=False), flush=True)
    return result
