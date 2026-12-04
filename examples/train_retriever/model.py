"""Build the encoder with the requested head."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sentence_transformers.sparse_encoder import SparseEncoder
from sentence_transformers.sparse_encoder.modules import SpladePooling, Transformer

from muscari.heads import (
    build_asymmetric_sae_encoder,
    build_sparse_encoder,
    build_vocabulary_encoder,
    combine_encoders,
    head_of,
    noise_token_ids,
    rescale_head,
)


def _energy_center(args: argparse.Namespace) -> float | str:
    """``--energy-center`` as the head takes it; the centre matters only when ``--energy`` is used."""
    if not args.energy:
        return 0.0

    return "auto" if args.energy_center == "auto" else float(args.energy_center)


def _sae_model(args: argparse.Namespace, queries: Sequence[str]) -> SparseEncoder:
    if not args.sae:
        raise SystemExit("--head sae needs --sae.")

    head_kwargs = {
        "trainable": args.trainable_sae,
        "saturation": args.sae_saturation,
        "latent_gate": args.sae_latent_gate,
        "masked_latents": args.sae_masked_latents,
        **({"special_token_ids": []} if args.pool_special_tokens else {}),
        **({"k": args.sae_k} if args.sae_k else {}),
    }
    if args.query_model:
        if args.bidirectional:
            raise SystemExit("--query-model cannot be combined with --bidirectional.")

        return build_asymmetric_sae_encoder(
            args.sae,
            args.query_model,
            list(queries)[: args.shift_texts],
            args.model,
            query_prompt=args.query_prompt or None,
            document_prompt=args.document_prompt or None,
            max_seq_length=args.max_seq_length,
            head_kwargs=head_kwargs,
            device=args.device,
        )

    return build_sparse_encoder(
        args.sae,
        args.model,
        query_prompt=args.query_prompt or None,
        document_prompt=args.document_prompt or None,
        max_seq_length=args.max_seq_length,
        head_kwargs=head_kwargs,
        bidirectional=args.bidirectional,
        device=args.device,
    )


def _vocabulary_model(args: argparse.Namespace, name: str, documents: Sequence[str]) -> SparseEncoder:
    model = build_vocabulary_encoder(
        name,
        shift=args.shift if args.shift == "auto" else float(args.shift),
        fan_out=args.fan_out,
        keep_special_tokens=args.pool_special_tokens,
        query_prompt=args.query_prompt or None,
        document_prompt=args.document_prompt or None,
        max_seq_length=args.max_seq_length,
        shift_texts=list(documents)[: args.shift_texts],
        shift_quantile=args.shift_quantile,
        head_divisor=args.head_divisor,
        fold=args.fold_vocabulary,
        probability_threshold=args.probability_threshold,
        temperature=args.logit_temperature,
        energy=args.energy,
        energy_center=_energy_center(args),
        saturate=not args.no_saturate,
        capacity=args.capacity,
        capacity_rate=args.capacity_rate,
        capacity_window=args.capacity_window,
        seed=args.seed,
        device=args.device,
    )
    if args.noise_tokens == "mask":
        # Both heads of a model with separate encoders; one and the same head otherwise.
        for route in ("query", "document"):
            head_of(model, route).masked_tokens = noise_dimensions(model, args)

    return model


def _splade_model(args: argparse.Namespace, name: str) -> SparseEncoder:
    """Sentence Transformers' ``SpladePooling`` unchanged, on the language-model head."""
    if args.noise_tokens == "mask" or args.fold_vocabulary:
        raise SystemExit("--noise-tokens mask and --fold-vocabulary need --head vocab.")

    transformer = Transformer(name, transformer_task="fill-mask", max_seq_length=args.max_seq_length)
    rescale_head(transformer, args.head_divisor)
    prompts = {
        name: prompt for name, prompt in (("query", args.query_prompt), ("document", args.document_prompt)) if prompt
    }

    return SparseEncoder(
        modules=[transformer, SpladePooling(pooling_strategy="max")],
        prompts=prompts or None,
        similarity_fn_name="dot",
        device=args.device,
    )


def _language_model_head(args: argparse.Namespace, name: str, documents: Sequence[str]) -> SparseEncoder:
    return _vocabulary_model(args, name, documents) if args.head == "vocab" else _splade_model(args, name)


def build_model(
    args: argparse.Namespace,
    documents: Sequence[str] = (),
    queries: Sequence[str] = (),
) -> SparseEncoder:
    """The encoder with the requested head; prompts are registered as "query" and "document".

    ``documents`` are the training texts from which ``--shift auto`` is estimated. With
    ``--query-model`` queries get that encoder with a head of their own: for a head on the
    language model the same kind of head, for an SAE head one stitched to the SAE on ``queries``.
    """
    if args.head == "sae":
        return _sae_model(args, queries)
    if not args.model:
        raise SystemExit(f"--head {args.head} needs --model.")

    model = _language_model_head(args, args.model, documents)
    if not args.query_model:
        return model

    return combine_encoders(_language_model_head(args, args.query_model, documents), model)


def noise_dimensions(model: SparseEncoder, args: argparse.Namespace) -> list[int]:
    """The vocabulary entries ``--noise-tokens`` acts on, of every kind ``noise_token_ids`` finds."""
    groups = noise_token_ids(model.tokenizer, single_ascii=args.noise_single_ascii, extra=args.noise_extra)
    return sorted({index for indices in groups.values() for index in indices})


def add_lora(model: SparseEncoder, args: argparse.Namespace) -> None:
    """Put low-rank adapters on the encoder; its own weights are frozen, the head keeps its setting."""
    try:
        from peft import LoraConfig
    except ImportError as error:
        raise SystemExit('--lora-rank needs peft: pip install "muscari[llm]"') from error

    model.add_adapter(
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank if args.lora_alpha is None else args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_targets,
        )
    )
