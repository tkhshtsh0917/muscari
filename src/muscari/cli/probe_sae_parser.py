"""Options of ``muscari probe-sae``."""

from __future__ import annotations

import argparse

from ..analysis import IDF_FORMS, TRANSFORMS
from ..data import BENCHMARKS
from .options import add_encoder_arguments, command_parser


def _add_data(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("data")
    group.add_argument("--benchmark", choices=sorted(BENCHMARKS), help="a known dataset; sets the options below")
    group.add_argument("--dataset", help="Hugging Face dataset id")
    group.add_argument("--data-files", nargs="+", help="local .jsonl, .parquet or .csv files")
    group.add_argument("--subsets", nargs="*", help="dataset configurations to concatenate")
    group.add_argument("--split", help="dataset split to read; default: test")
    group.add_argument("--query-column", help="column with the query text; default: query")
    group.add_argument("--document-column", help="column with the candidate document; default: text")
    group.add_argument("--label-column", help="column with the relevance label, positive if relevant; default: label")
    group.add_argument("--group-column", help="column that identifies the query; default: the query text")
    group.add_argument(
        "--title-column",
        help='column with a document title; the document becomes "{title} {text}" as in JQaRA',
    )
    group.add_argument("--without-title", action="store_true", help="ignore the title column of the benchmark")
    group.add_argument("--query-prompt", help="prompt the encoder expects for queries")
    group.add_argument("--document-prompt", help="prompt the encoder expects for documents")
    group.add_argument("--max-queries", type=int, default=300, help="queries to sample; 0 uses all of them")
    group.add_argument("--seed", type=int, default=42, help="seed for the sample of queries and for tie-breaking")


def _add_bm25(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("BM25 over summed activations (Latent Terms, arXiv 2605.29384)")
    group.add_argument("--bm25-k1", type=float, default=8.0, help="saturation; the paper's default")
    group.add_argument("--bm25-b", type=float, default=0.7, help="length normalisation; the paper's default")
    group.add_argument(
        "--bm25-transform",
        choices=sorted(TRANSFORMS),
        default="sqrt",
        help="applied to the summed activations; the paper's default is the square root",
    )
    group.add_argument(
        "--bm25-idf",
        choices=sorted(IDF_FORMS),
        default="lucene",
        help="lucene is never negative; okapi is the paper's and is negative for latents active in most documents",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser(
        "probe-sae",
        "Rerank candidates with the frozen encoder and an exported SAE, with nothing trained. Reads a "
        "reranking dataset with one candidate document per row. Reports the ranking quality of the "
        "encoder's mean-pooled embeddings with and without the SAE in the path, and of the SAE's pooled "
        "features on their own. Encoder settings that are omitted are taken from the SAE's sae_config.json.",
    )
    parser.add_argument(
        "--sae", required=True, help="directory or Hub repository with sae.safetensors and sae_config.json"
    )
    parser.add_argument("--out", help="also write the result to this JSON file")
    parser.add_argument(
        "--masked-latents",
        type=int,
        nargs="*",
        default=[],
        help="latents to leave out of the sparse vectors, as masked_latents does in an SAE head",
    )
    add_encoder_arguments(parser, for_training=False)
    _add_data(parser)
    _add_bm25(parser)
    return parser
