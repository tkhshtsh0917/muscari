"""Adapt a decoder language model to bidirectional attention with masked next-token prediction.

A decoder that suddenly sees the whole text was never trained to use what comes after a token.
LLM2Vec (BehnamGhader et al., arXiv 2404.05961) adapts it with masked next-token prediction: a
share of the input tokens is replaced by a mask token, the model reads the text with
bidirectional attention, and the token at a masked position ``i`` is predicted from the logits
at position ``i - 1``, the place a decoder predicts it from anyway. SPLARE (arXiv 2603.13277)
runs this stage before retrieval training, masking 20% of the tokens for 10,000 steps.

This script trains low-rank adapters with that objective and saves the model with the adapters
merged in, so that the retrieval script can start from it:

    python examples/adapt_bidirectional.py --model Qwen/Qwen3-1.7B-Base \\
        --data-files corpus.txt --lora-targets q_proj k_proj v_proj o_proj --out-dir runs/bidirectional
    python examples/train_retriever @examples/train_retriever/recipes/splare.args --model runs/bidirectional ...

What the sources state and what is this script's choice: the 20% and the 10,000 steps are
SPLARE's; LLM2Vec uses the underscore as the mask token for models without one and trains
adapters of rank 16 with alpha 32 for 1,000 steps. Learning rate, batch size and length are not
given by SPLARE and are defaults of this script. Every masked position gets the mask token;
LLM2Vec also tries BERT's mix of random and unchanged tokens and picks per model.

Requires ``peft`` (the ``llm`` extra). The whole model is adapted, with its language-model
head; an SAE of an inner layer is trained on the original model, and SPLARE uses it unchanged
on the adapted one.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from muscari.data import load_rows
from muscari.heads import bidirectional_mask


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    parser.add_argument("--model", required=True, help="a decoder language model with its language-model head")
    parser.add_argument("--out-dir", required=True, help="directory for the adapted model, adapters merged in")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset id")
    source.add_argument("--data-files", nargs="+", help="local .txt, .jsonl or .parquet files")
    parser.add_argument("--subsets", nargs="*")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--mask-token", default="_", help="a single vocabulary entry that stands for a masked token")
    parser.add_argument("--mask-share", type=float, default=0.2, help="share of the tokens that are masked")
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", nargs="+", metavar="MODULE", help="default: peft's choice")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def mask_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_id: int,
    share: float,
    special_ids: Sequence[int],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(masked input, labels)``: labels hold the original token where one was masked and -100 elsewhere.

    Padding, special tokens and the first position of a row are never masked; the first has no
    position before it to predict it from.
    """
    eligible = attention_mask.bool() & ~torch.isin(input_ids, torch.tensor(list(special_ids), dtype=input_ids.dtype))
    eligible[:, 0] = False
    chosen = eligible & (torch.rand(input_ids.shape, generator=generator) < share)
    return input_ids.masked_fill(chosen, mask_id), input_ids.masked_fill(~chosen, -100)


def masked_next_token_loss(model: Any, batch: dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the masked tokens, each predicted from the position before it, under bidirectional attention."""
    dtype = next(model.parameters()).dtype
    logits = model(
        input_ids=batch["input_ids"], attention_mask=bidirectional_mask(batch["attention_mask"], dtype)
    ).logits
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as error:
        raise SystemExit('This script needs peft: pip install "muscari[llm]"') from error

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    mask_id = tokenizer.convert_tokens_to_ids(args.mask_token)
    if not isinstance(mask_id, int) or mask_id == tokenizer.unk_token_id:
        raise SystemExit(f"{args.mask_token!r} is not a single vocabulary entry; choose another --mask-token.")

    rows = load_rows(
        dataset=args.dataset,
        subsets=args.subsets,
        data_files=args.data_files,
        split=args.split,
        column_names=[args.text_column],
        seed=args.seed,
    )
    texts = [
        row[args.text_column] for row in rows if isinstance(row.get(args.text_column), str) and row[args.text_column]
    ]
    if not texts:
        raise SystemExit(f"No text in column {args.text_column!r}.")

    base = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_targets,
        ),
    ).to(args.device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    warmup = max(1, int(args.max_steps * args.warmup_ratio))
    generator = torch.Generator().manual_seed(args.seed)
    special_ids = sorted(set(tokenizer.all_special_ids))
    log: list[dict[str, float]] = []

    model.train()
    for step in range(args.max_steps):
        chosen = torch.randint(len(texts), (args.batch_size,), generator=generator).tolist()
        batch = tokenizer(
            [texts[index] for index in chosen],
            padding=True,
            truncation=True,
            max_length=args.max_seq_length,
            return_tensors="pt",
        )
        masked, labels = mask_tokens(
            batch["input_ids"], batch["attention_mask"], mask_id, args.mask_share, special_ids, generator
        )
        inputs = {"input_ids": masked.to(args.device), "attention_mask": batch["attention_mask"].to(args.device)}
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * min(1.0, (step + 1) / warmup)
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16):
            loss = masked_next_token_loss(model, inputs, labels.to(args.device))
        if not math.isfinite(loss.item()):
            continue  # a batch in which nothing was masked
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step % max(1, args.max_steps // 20) == 0 or step == args.max_steps - 1:
            log.append({"step": step + 1, "loss": loss.item()})
            print(json.dumps(log[-1]), flush=True)

    out = Path(args.out_dir)
    # peft hands merge_and_unload on to its LoRA model through __getattr__, which its types do not show.
    merged = cast(Any, model).merge_and_unload()
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)
    result = {
        "model": Path(args.model).name if Path(args.model).exists() else args.model,
        "mask_token": args.mask_token,
        "mask_share": args.mask_share,
        "max_steps": args.max_steps,
        "lora_rank": args.lora_rank,
        "texts": len(texts),
        "log": log,
    }
    (out / "adaptation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
