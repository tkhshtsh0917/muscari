#!/usr/bin/env python3
"""Train a SPLADE-style retriever on the language-model head, with SPARSEUP's shift and fan-out.

``muscari.heads.build_vocabulary_encoder`` puts ``VocabularyPooling`` on the masked-language-model
head: the logits of the content tokens are shifted down by ``theta`` (``--shift auto`` takes the
``--shift-quantile`` of the logits of training documents), each token keeps its ``--fan-out``
largest, and entries that differ only in case or word-boundary marker are merged
(``--fold-vocabulary``). SPARSEUP (arXiv 2611.09680) reports ``theta = 15`` for ModernBERT and a
fan-out of 12. ``--probability-threshold`` replaces the shift by this project's experimental
normalised scores. The encoder must still have its language-model head.

    python examples/train_vocabulary_head.py --model sbintuitions/modernbert-ja-30m \\
        --dataset cl-nagoya/ruri-v3-dataset-ft --subsets jsquad \\
        --query-column anc --positive-column pos --max-steps 1000 --out-dir runs/vocabulary-head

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
from muscari.heads import build_vocabulary_encoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--model", required=True, help="encoder with its language-model head")
    parser.add_argument("--shift", default="auto", help='logit shift theta, or "auto"')
    parser.add_argument("--shift-quantile", type=float, default=0.999, help="quantile that auto takes")
    parser.add_argument("--fan-out", type=int, default=12, help="logits kept per token")
    parser.add_argument("--fold-vocabulary", action="store_true", help="merge entries differing in case or marker")
    parser.add_argument(
        "--probability-threshold", type=float, help="normalised scores instead of a shift (experimental)"
    )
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


def shift(args: argparse.Namespace) -> float | str:
    """The shift the head starts with; normalised scores take none."""
    if args.probability_threshold is not None:
        return 0.0

    return "auto" if args.shift == "auto" else float(args.shift)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    dataset = pairs(args)
    model = build_vocabulary_encoder(
        args.model,
        shift=shift(args),
        fan_out=args.fan_out,
        fold=args.fold_vocabulary,
        probability_threshold=args.probability_threshold,
        shift_texts=dataset["positive"][:256],
        shift_quantile=args.shift_quantile,
        prompts={"query": args.query_prompt or None, "document": args.document_prompt or None},
        max_seq_length=args.max_seq_length,
        device=args.device,
    )
    print(f"shift {model[-1].shift:.2f}, fan-out {model[-1].fan_out}")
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
    SparseEncoderTrainer(model=model, args=training, train_dataset=dataset, loss=loss).train()

    model.save(f"{args.out_dir}/model")
    print(f"saved to {args.out_dir}/model; try: python examples/use_retriever.py --model {args.out_dir}/model")


if __name__ == "__main__":
    main()
