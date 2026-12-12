"""Decoder language models: adapters on a cut bidirectional decoder, and adaptation by masked prediction."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tiny import HIDDEN_SIZE
from transformers import AutoModel

from muscari import TopKSAE, load_sae, save_topk_sae

pytest.importorskip("sentence_transformers")

from sentence_transformers.sparse_encoder import SparseEncoder  # noqa: E402
from support_heads_decoder import TEXTS, states

from muscari.heads import DecoderTransformer, build_sparse_encoder  # noqa: E402


def test_adapters_train_on_a_cut_bidirectional_decoder_and_the_model_reloads(decoder_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("peft")
    import importlib
    import json
    import sys

    from tiny import make_rows, write_jsonl

    examples = str(Path(__file__).resolve().parents[1] / "examples")
    sys.path.insert(0, examples)
    try:
        example = importlib.import_module("train_retriever")
    finally:
        sys.path.remove(examples)
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"layer": 2, "max_seq_length": 32})
    rows = [{**row, "score.pos": 4.0, "score.neg": [1.0, 0.0]} for row in make_rows(48)]
    train = write_jsonl(tmp_path / "train.jsonl", rows)
    candidates = [
        {"q_id": f"q{index}", "query": row["anc"], "text": text, "label": label}
        for index, row in enumerate(make_rows(8, seed=7))
        for text, label in ((row["neg"][0], 0), (row["pos"], 1))
    ]
    rerank = write_jsonl(tmp_path / "rerank.jsonl", candidates)
    assert example.__file__ is not None
    recipe = Path(example.__file__).parent / "recipes" / "splare.args"
    args = example.build_parser().parse_args(
        [
            f"@{recipe}",
            *("--sae", str(sae_dir), "--model", str(decoder_dir), "--out-dir", str(tmp_path / "out")),
            *("--data-files", str(train), "--query-column", "anc", "--positive-column", "pos"),
            *("--negative-column", "neg", "--negatives", "2"),
            *("--positive-score-column", "score.pos", "--negative-score-column", "score.neg"),
            *("--lora-rank", "4", "--lora-targets", "q_proj", "v_proj"),
            *("--max-steps", "3", "--batch-size", "4", "--gradient-accumulation", "1", "--learning-rate", "1e-2"),
            *("--max-seq-length", "32", "--no-bf16", "--device", "cpu"),
            *("--eval-data-files", str(rerank), "--eval-group-column", "q_id", "--eval-max-queries", "0"),
        ]
    )
    written = example.build_parser().parse_args([f"@{recipe}", "--out-dir", "x", "--data-files", "x"])

    result = example.run(args)

    assert (written.lora_rank, written.student_temperature, written.contrastive_weight) == (64, 80.0, 0.0)
    assert written.bidirectional and example.regularizer_weights(written) == (1e-4, 1e-4)
    assert result["bidirectional"] is True and result["lora_rank"] == 4
    assert (
        0
        < result["trainable_parameters"]
        < sum(p.numel() for p in AutoModel.from_pretrained(str(decoder_dir)).parameters())
    )
    assert json.loads((tmp_path / "out" / "results.json").read_text())["head"] == "sae"

    trained = SparseEncoder(str(tmp_path / "out" / "model"), device="cpu", trust_remote_code=True)
    assert isinstance(trained[0], DecoderTransformer) and (trained[0].state_layer, trained[0].bidirectional) == (
        2,
        True,
    )
    plain = build_sparse_encoder(load_sae(sae_dir), str(decoder_dir), bidirectional=True, device="cpu")
    after = trained.encode_document(TEXTS, convert_to_sparse_tensor=False)
    assert after.shape == (2, 96) and not torch.allclose(
        after, plain.encode_document(TEXTS, convert_to_sparse_tensor=False)
    )


def test_masked_next_token_prediction_adapts_a_decoder_and_saves_it_merged(decoder_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("peft")
    import importlib.util

    from tiny import WORDS, make_rows

    spec = importlib.util.spec_from_file_location(
        "muscari_adapt_bidirectional", Path(__file__).resolve().parents[1] / "examples" / "adapt_bidirectional.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    input_ids = torch.tensor([[2, 5, 6, 7, 8, 9], [2, 5, 6, 0, 0, 0]])
    attention = (input_ids != 0).long()
    masked, labels = script.mask_tokens(input_ids, attention, 4, 1.0, [0, 2], torch.Generator().manual_seed(0))
    assert masked.tolist() == [[2, 4, 4, 4, 4, 4], [2, 4, 4, 0, 0, 0]]  # all but the start token and the padding
    assert labels.tolist() == [[-100, 5, 6, 7, 8, 9], [-100, 5, 6, -100, -100, -100]]

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(row["pos"] for row in make_rows(40)) + "\n", encoding="utf-8")
    result = script.run(
        script.build_parser().parse_args(
            [
                *("--model", str(decoder_dir), "--out-dir", str(tmp_path / "adapted"), "--data-files", str(corpus)),
                *("--mask-token", WORDS[0], "--mask-share", "0.3", "--max-steps", "6", "--batch-size", "8"),
                *("--max-seq-length", "16", "--learning-rate", "1e-2", "--lora-rank", "4"),
                *("--lora-targets", "q_proj", "v_proj", "--device", "cpu"),
            ]
        )
    )

    assert (
        result["max_steps"] == 6
        and result["log"][-1]["step"] == 6
        and (tmp_path / "adapted" / "adaptation.json").is_file()
    )
    before = states(DecoderTransformer(str(decoder_dir), bidirectional=True), TEXTS)[0]
    after = states(DecoderTransformer(str(tmp_path / "adapted"), bidirectional=True), TEXTS)[0]
    assert after.shape == before.shape and not torch.allclose(after, before, atol=1e-5)
    with pytest.raises(SystemExit, match="mask-token"):
        script.run(
            script.build_parser().parse_args(
                ["--model", str(decoder_dir), "--out-dir", str(tmp_path / "x"), "--data-files", str(corpus)]
            )
        )
