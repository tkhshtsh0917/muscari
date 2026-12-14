"""``muscari train-sae`` end to end: provenance, resuming and the two trainers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from support_cli import read_json, train_arguments
from tiny import DOCUMENT_PROMPT, QUERY_PROMPT

from muscari import load_sae
from muscari.cli import main


def config_tokens_trained(out: Path) -> int:
    return int(read_json(out / "sae_config.json")["tokens_trained"])


def test_training_writes_an_evaluated_sae_with_provenance(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))

    metrics = read_json(out / "metrics.json")
    assert 0 < metrics["fvu"] < 1.0
    assert metrics["eval_tokens"] == 1000 and metrics["l0"] <= 4
    assert metrics["tokens_encoded"] >= 20_000

    config = read_json(out / "sae_config.json")
    assert config["trainer"] == "topk" and config["tokens_trained"] == 156 * 128
    assert (config["num_latents"], config["k"], config["d_in"]) == (128, 4, 32)
    assert config["columns"] == {"anc": QUERY_PROMPT, "pos": DOCUMENT_PROMPT, "neg": DOCUMENT_PROMPT}
    assert config["layer"] == "last_hidden_state" and config["include_prompt"] is False

    assert sum(metrics["tokens_encoded_by_kind"].values()) == metrics["tokens_encoded"]
    assert set(metrics["tokens_encoded_by_kind"]) == {QUERY_PROMPT, DOCUMENT_PROMPT}
    assert metrics["epochs_started"] >= 2  # 300 rows hold fewer than 20,000 tokens
    assert 0.0 <= metrics["train_unused_frac"] <= 1.0
    assert metrics["train_unused_window_tokens"] == config_tokens_trained(out)
    assert metrics["encoder_seconds"] > 0 and metrics["sae_seconds"] > 0
    assert metrics["wall_seconds"] >= metrics["encoder_seconds"]
    assert sum(group["token_share"] for group in metrics["by_kind"].values()) == pytest.approx(1.0)
    assert sum(group["tokens"] for group in metrics["by_kind"].values()) == metrics["eval_tokens"]
    assert all(0 < group["fvu"] < 1.5 for group in metrics["by_kind"].values())

    pooled = metrics["text_level"]["by_kind"]
    assert set(pooled) == {QUERY_PROMPT, DOCUMENT_PROMPT}
    assert pooled[QUERY_PROMPT]["tokens_per_text"] < pooled[DOCUMENT_PROMPT]["tokens_per_text"]
    assert 4 <= pooled[QUERY_PROMPT]["l0"] <= 4 * pooled[QUERY_PROMPT]["tokens_per_text"]  # k = 4 per token
    assert len(metrics["text_level"]["flops"]) == 3 and all(e["flops"] > 0 for e in metrics["text_level"]["flops"])
    assert QUERY_PROMPT in (out / "metrics.json").read_text(encoding="utf-8")  # prompts stay readable

    log_lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"step"')]
    assert log_lines[-1]["step"] == 156
    assert load_sae(out).num_latents == 128


def test_outputs_record_file_names_without_directories(tiny_model_dir: Path, data_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    main(train_arguments(tiny_model_dir, data_file, out))

    config_text = (out / "sae_config.json").read_text(encoding="utf-8")
    config = json.loads(config_text)

    assert config["base_model"] == tiny_model_dir.name
    assert config["dataset"] == ["rows.jsonl"]
    assert str(tmp_path) not in config_text


def test_resume_continues_from_the_checkpoint(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    arguments = train_arguments(tiny_model_dir, data_file, out)
    main([*arguments, "--checkpoint-every", "50"])
    capsys.readouterr()

    checkpoint = torch.load(out / "checkpoint.pt", weights_only=True)
    assert checkpoint["step"] == 156 and checkpoint["data"]["texts_seen"] > 0

    extended = [argument if argument != "20000" else "40000" for argument in arguments]
    main([*extended, "--checkpoint-every", "50", "--resume"])
    captured = capsys.readouterr()

    steps = [json.loads(line)["step"] for line in captured.out.splitlines() if line.startswith('{"step"')]
    assert steps[0] == 200 and steps[-1] == 312
    assert "resumed at step 156" in captured.err
    assert read_json(out / "sae_config.json")["tokens_trained"] == 312 * 128


def test_resume_without_a_checkpoint_is_refused(tiny_model_dir: Path, data_file: Path, tmp_path: Path) -> None:
    arguments = train_arguments(tiny_model_dir, data_file, tmp_path / "run")

    with pytest.raises(SystemExit, match="none was found"):
        main([*arguments, "--resume"])


def test_resume_is_refused_for_the_saelens_trainer(tiny_model_dir: Path, data_file: Path, tmp_path: Path) -> None:
    arguments = train_arguments(tiny_model_dir, data_file, tmp_path / "run", trainer="saelens")

    with pytest.raises(SystemExit, match="only supported by the topk trainer"):
        main([*arguments, "--resume"])


@pytest.mark.parametrize("architecture", ["topk", "batchtopk"])
def test_saelens_trainer_runs_end_to_end(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, architecture: str
) -> None:
    pytest.importorskip("sae_lens")
    out = tmp_path / "run"
    main([*train_arguments(tiny_model_dir, data_file, out, trainer="saelens"), "--architecture", architecture])

    assert read_json(out / "sae_config.json")["trainer"] == f"saelens-{architecture}"
    assert 0 < read_json(out / "metrics.json")["fvu"] < 1.5


def test_training_on_unit_length_activations_is_recorded_and_checked_on_resume(
    tiny_model_dir: Path, data_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    arguments = [*train_arguments(tiny_model_dir, data_file, out), "--checkpoint-every", "50"]
    main([*arguments, "--normalize-inputs"])
    capsys.readouterr()

    config = read_json(out / "sae_config.json")
    sae = load_sae(out)
    assert config["normalize_inputs"] is True and config["format_version"] == 1
    assert sae.normalize_inputs and 0 < read_json(out / "metrics.json")["fvu"] < 1.0
    # The decoder bias was fitted to unit-length activations, so it cannot be longer than one.
    assert sae.decoder_bias.norm() <= 1.0 + 1e-4

    with pytest.raises(SystemExit, match="--normalize-inputs"):
        main([*arguments, "--resume"])


def test_help_shows_defaults_only_where_there_is_one() -> None:
    from muscari.cli.train_sae_parser import build_parser

    text = " ".join(build_parser().format_help().split())

    assert "default: None" not in text
    assert "shuffle buffer size in tokens (default: 524288)" in text
    assert text.count("default: max(200000, 32 * latents)") == 1
