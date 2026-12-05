#!/usr/bin/env python3
"""Train a sparse retriever whose dimensions are the latents of an SAE, with nothing but the essentials.

This is the plainest form of an SAE-based SPLADE: an exported SAE goes on its encoder as the
head (``muscari.heads.build_sparse_encoder``), the SAE stays frozen, and the encoder learns
with Sentence Transformers' trainer, an in-batch contrastive loss and the FLOPS regulariser.
``examples/train_retriever`` is the same with every option: hard negatives, distillation,
caps, published recipes, and evaluation before and after.

    python examples/train_sae_head.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k \\
        --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \\
        --query-column anc --positive-column pos --max-steps 1000 --out-dir runs/sae-head

Needs the "retrieval" extra. The defaults are a starting point, not tuned values.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from datasets import Dataset
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.sparse_encoder import SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.sparse_encoder.losses import SparseMultipleNegativesRankingLoss, SpladeLoss

from muscari.data import load_rows
from muscari.heads import build_sparse_encoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--sae", required=True, help="directory or Hub repository of an exported SAE")
    parser.add_argument("--model", help="encoder; default: the base model recorded with the SAE")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset id")
    source.add_argument("--data-files", nargs="+", help="local .jsonl, .parquet or .csv files")
    parser.add_argument("--subsets", nargs="*", help="dataset configurations to concatenate")
    parser.add_argument("--query-column", default="query")
    parser.add_argument("--positive-column", default="positive")
    parser.add_argument("--query-prompt", default="", help="prompt the encoder expects for queries")
    parser.add_argument("--document-prompt", default="", help="prompt the encoder expects for documents")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--regularizer-weight", type=float, default=3.33e-5, help="FLOPS weight for both sides")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--device", help="default: chosen by Sentence Transformers")
    parser.add_argument("--out-dir", required=True)
    return parser


def pairs(args: argparse.Namespace) -> Dataset:
    """``anchor`` and ``positive`` columns, enough rows for ``--max-steps`` batches."""
    rows = load_rows(
        dataset=args.dataset,
        subsets=args.subsets,
        data_files=args.data_files,
        split="train",
        column_names=[args.query_column, args.positive_column],
        seed=42,
    )
    wanted = args.max_steps * args.batch_size
    kept = [row for row in rows if row.get(args.query_column) and row.get(args.positive_column)][:wanted]

    return Dataset.from_dict(
        {
            "anchor": [str(row[args.query_column]) for row in kept],
            "positive": [str(row[args.positive_column]) for row in kept],
        }
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model = build_sparse_encoder(
        args.sae,
        args.model,
        prompts={"query": args.query_prompt or None, "document": args.document_prompt or None},
        max_seq_length=args.max_seq_length,
        device=args.device,
    )
    loss = SpladeLoss(
        model,
        SparseMultipleNegativesRankingLoss(model),
        query_regularizer_weight=args.regularizer_weight,
        document_regularizer_weight=args.regularizer_weight,
    )

    prompts = {"anchor": args.query_prompt, "positive": args.document_prompt}
    training = SparseEncoderTrainingArguments(
        output_dir=f"{args.out_dir}/checkpoints",
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.max_steps // 20,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={column: prompt for column, prompt in prompts.items() if prompt} or None,
        save_strategy="no",
        report_to="none",
        use_cpu=args.device == "cpu",
    )
    SparseEncoderTrainer(model=model, args=training, train_dataset=pairs(args), loss=loss).train()

    model.save(f"{args.out_dir}/model")
    print(f"saved to {args.out_dir}/model; try: python examples/use_retriever.py --model {args.out_dir}/model")


if __name__ == "__main__":
    main()
