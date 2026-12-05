#!/usr/bin/env python3
"""Use an exported SAE on its own: which latents fire on which tokens, and why two texts match.

No retrieval training is involved. The encoder turns each text into token states, the SAE turns
every content token into a few active latents, and the maximum over the tokens of
``log(1 + activation)`` gives each text a sparse vector, which is what an SAE-based retriever
starts from before it is trained. For each document the script lists the latents it shares with
the query and the token of either text behind each one: that is the explanation of the score,
and a relevant document that shares nothing with the query is a failure of the representation.

    python examples/use_sae.py --sae tkhshtsh0917/modernbert-ja-310m-sae-65k \\
        --query "名古屋の名物料理は？" \\
        --documents "味噌カツは名古屋の名物です。" "富士山は日本一高い山です。"

``--sae`` is a local directory or a Hugging Face Hub repository; the encoder is the base model
the SAE records, unless ``--model`` names another one with the same hidden states.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from muscari import EncoderActivationSource, ExportedSAE, load_sae, shared_latents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--sae", required=True, help="directory or Hub repository of an exported SAE")
    parser.add_argument("--model", help="encoder; default: the base model recorded with the SAE")
    parser.add_argument("--query", default="名古屋の名物料理は？")
    parser.add_argument(
        "--documents", nargs="+", default=["味噌カツは名古屋の名物です。", "富士山は日本一高い山です。"]
    )
    parser.add_argument("--query-prompt", default="", help="prompt the encoder expects for queries")
    parser.add_argument("--document-prompt", default="", help="prompt the encoder expects for documents")
    parser.add_argument("--top", type=int, default=5, help="latents shown per token and per document")
    parser.add_argument("--device", default="auto")
    return parser


def pooled(features: torch.Tensor) -> torch.Tensor:
    """The text's sparse vector: the maximum over its tokens of ``log(1 + activation)``."""
    return torch.log1p(features).amax(dim=0)


def show_tokens(source: EncoderActivationSource, sae: ExportedSAE, text: str, prompt: str, top: int) -> torch.Tensor:
    """Print the strongest latents of every content token and return the token features."""
    batch = source.encode_texts([prompt], [text])  # a kind that is not a prompt name is the prompt itself
    states = batch.activations
    features = sae.encode(states)
    tokens = source.tokenizer.convert_ids_to_tokens(batch.token_ids.tolist())

    fvu = ((states - sae.reconstruct(states)).pow(2).sum() / (states - states.mean(0)).pow(2).sum()).item()
    print(f"\n{text}  ({len(tokens)} content tokens, reconstruction FVU {fvu:.3f})")

    for token, row in zip(tokens, features, strict=True):
        values, latents = row.topk(top)
        listed = "  ".join(f"{int(latent)}:{float(value):.2f}" for value, latent in zip(values, latents, strict=True))
        print(f"  {token:>12}  {listed}")

    return features


def show_shared(source: EncoderActivationSource, sae: ExportedSAE, args: argparse.Namespace, document: str) -> None:
    """Print the latents the query and ``document`` share, with the token of each text behind them."""
    shared = shared_latents(
        source,
        sae,
        args.query,
        document,
        query_prompt=args.query_prompt,
        document_prompt=args.document_prompt,
        top=args.top,
    )

    for entry in shared:
        print(f"       #{entry.latent:<6} {entry.weight:6.2f}  {entry.query_token} ↔ {entry.document_token}")

    if not shared:
        print("       no shared latent")


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    sae = load_sae(args.sae)
    source = EncoderActivationSource.from_pretrained(
        args.model or sae.config["base_model"],
        max_seq_length=int(sae.config.get("max_seq_length", 512)),
        device=args.device,
    )
    sae = sae.to(source.device)
    print(f"SAE: {sae.num_latents} latents, k = {sae.config.get('k')}, on {sae.config.get('base_model')}")

    query = pooled(show_tokens(source, sae, args.query, args.query_prompt, args.top))
    documents = [pooled(show_tokens(source, sae, text, args.document_prompt, args.top)) for text in args.documents]

    print("\nDocuments by the dot product of the pooled vectors (no training),")
    print("each with the latents it shares with the query: latent, share of the score, tokens.")
    scores = torch.stack([query @ document for document in documents])
    for rank, index in enumerate(scores.argsort(descending=True).tolist(), start=1):
        shared = int(((query > 0) & (documents[index] > 0)).sum())
        print(f"  {rank}. {float(scores[index]):7.3f}  {shared:3d} shared latents  {args.documents[index]}")
        show_shared(source, sae, args, args.documents[index])


if __name__ == "__main__":
    main()
