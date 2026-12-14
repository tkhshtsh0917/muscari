"""``muscari import-sae``: wrap the weights of a Top-K SAE trained elsewhere in muscari's format.

``muscari.sae.importing`` describes the layouts it reads and how to check the bias convention.
"""

from __future__ import annotations

import argparse
import json

from ..data import TextColumn
from ..sae import LAYOUTS, import_sae, read_config
from .options import command_parser


def build_parser() -> argparse.ArgumentParser:
    parser = command_parser("import-sae", "Wrap the weights of a Top-K SAE trained elsewhere in muscari's format.")
    parser.add_argument("--weights", required=True, help="safetensors or .pt file of the SAE")
    parser.add_argument(
        "--layout",
        choices=sorted(LAYOUTS),
        default="muscari",
        help="tensor names of the source; qwen-scope is experimental",
    )
    parser.add_argument("--k", type=int, required=True, help="active latents per token")
    parser.add_argument("--model", required=True, help="the encoder the SAE was trained on")
    parser.add_argument("--max-seq-length", type=int, required=True, help="token limit to read texts with")
    parser.add_argument("--layer", default="last_hidden_state", help="last_hidden_state or an index into hidden_states")
    parser.add_argument(
        "--columns",
        nargs="+",
        default=[],
        type=TextColumn.parse,
        help='text columns as "name:label=prompt", as in muscari train-sae --columns',
    )
    parser.add_argument("--fold-decoder-bias", action="store_true", help="the source keeps the raw encoder bias")
    parser.add_argument(
        "--normalize-inputs", action="store_true", help="the SAE was trained on activations scaled to unit length"
    )
    parser.add_argument("--source", help="name to record for the source; default: the file name")
    parser.add_argument("--out-dir", required=True, help="directory for the exported SAE")
    return parser


def run(args: argparse.Namespace) -> None:
    out = import_sae(
        args.weights,
        args.out_dir,
        k=args.k,
        base_model=args.model,
        max_seq_length=args.max_seq_length,
        columns=args.columns,
        layer=args.layer,
        layout=args.layout,
        fold_decoder_bias=args.fold_decoder_bias,
        normalize_inputs=args.normalize_inputs,
        source=args.source,
    )

    config = read_config(out)
    print(json.dumps({key: config[key] for key in ("d_in", "num_latents", "k", "base_model")}, ensure_ascii=False))
