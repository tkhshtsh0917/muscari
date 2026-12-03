"""``muscari probe-sae``: rerank with the frozen encoder and an exported SAE, with nothing trained."""

from __future__ import annotations

import argparse
from typing import Any

from ..analysis import BM25Settings, RerankingExample, group_reranking_rows, probe_reranking
from ..data import BENCHMARKS, load_rows, public_name
from ..sae import load_sae, read_config, resolve_sae_dir
from .opened import recorded_layer, recorded_model
from .options import build_source, write_result
from .probe_sae_parser import build_parser

__all__ = ["build_parser", "run"]


class _Settings:
    """A data option from the command line, or else from the benchmark preset, or else a default."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.preset = BENCHMARKS.get(args.benchmark, {})

    def __call__(self, name: str, default: str | None = None) -> str | None:
        value: str | None = getattr(self.args, name)
        return value if value is not None else self.preset.get(name, default)


def _check(args: argparse.Namespace, config: dict[str, Any], dataset: str | None) -> None:
    if not dataset and not args.data_files:
        raise SystemExit("probe-sae needs --benchmark, --dataset or --data-files.")
    if recorded_layer(args, config) is not None:
        raise SystemExit("probe-sae needs an SAE trained on last_hidden_state.")

    trained_prompts = sorted({prompt for prompt in config.get("columns", {}).values() if prompt})
    if trained_prompts and (args.query_prompt is None or args.document_prompt is None):
        raise SystemExit(
            f"The SAE was trained with the prompts {trained_prompts}. Give --query-prompt and "
            "--document-prompt; pass an empty string to use none."
        )


def _examples(args: argparse.Namespace, setting: _Settings, dataset: str | None) -> list[RerankingExample]:
    defaults = (("query_column", "query"), ("document_column", "text"), ("label_column", "label"))
    columns = {name: str(setting(name, default)) for name, default in defaults}
    group_column = setting("group_column")
    title_column = None if args.without_title else setting("title_column")

    rows = load_rows(
        dataset=dataset,
        subsets=args.subsets,
        data_files=args.data_files,
        split=str(setting("split", "test")),
        column_names=[*columns.values(), *(name for name in (group_column, title_column) if name)],
        seed=args.seed,
    )
    return group_reranking_rows(
        rows,
        **columns,
        group_column=group_column,
        title_column=title_column,
        max_queries=args.max_queries or None,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``probe-sae`` and return the result."""
    sae_dir = resolve_sae_dir(args.sae)
    config = read_config(sae_dir)
    setting = _Settings(args)
    dataset = setting("dataset")
    _check(args, config, dataset)

    model = recorded_model(args, config)
    examples = _examples(args, setting, dataset)
    source = build_source(
        args,
        model=model,
        columns=[],
        max_seq_length=args.max_seq_length or int(config.get("max_seq_length", 1024)),
        layer=None,
        include_prompt=args.include_prompt or bool(config.get("include_prompt", False)),
    )

    result: dict[str, Any] = {
        "base_model": public_name(model),
        "dataset": [public_name(name) for name in args.data_files] if args.data_files else dataset,
        "split": setting("split", "test"),
        "title_column": None if args.without_title else setting("title_column"),
        "query_prompt": args.query_prompt or "",
        "document_prompt": args.document_prompt or "",
        "seed": args.seed,
    }
    result.update(
        probe_reranking(
            source,
            load_sae(sae_dir, source.device),
            examples,
            query_kind=args.query_prompt or "",
            document_kind=args.document_prompt or "",
            seed=args.seed,
            bm25=BM25Settings(args.bm25_k1, args.bm25_b, args.bm25_transform, args.bm25_idf),
            masked_latents=args.masked_latents,
        )
    )

    write_result(result, args.out)
    return result
