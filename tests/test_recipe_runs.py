"""The retrieval example as a run: checkpoints, excluded queries, diagnostics and two stages."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from tiny import HIDDEN_SIZE

from muscari import TopKSAE, save_topk_sae

pytest.importorskip("sentence_transformers")
pytest.importorskip("accelerate")

from support_recipe import RECIPE_DIR, arguments


def test_a_stopped_run_continues_from_its_checkpoint(
    example: ModuleType, tiny_model_dir: Path, data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42)
    sae_dir = save_topk_sae(tmp_path / "sae", TopKSAE(HIDDEN_SIZE, 96, 4), {"max_seq_length": 32})
    out = tmp_path / "out"
    args = arguments(example, "sae", tiny_model_dir, data, out, "--sae", str(sae_dir), "--max-steps", "10")
    first = example.run(args)
    assert not first["resumed"] and sorted(path.name for path in (out / "checkpoints").iterdir()) == ["checkpoint-10"]

    calls: list[int] = []
    run_module = importlib.import_module("train_retriever.run")
    original = run_module.evaluate

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "evaluate", counted)
    (out / "results.json").unlink()
    again = example.run(args)

    assert again["resumed"] and again["before"] == first["before"]
    assert len(calls) == 1  # only the evaluation after training ran again

    # Other options in the same folder would continue one run under the description of another.
    other = arguments(
        example, "sae", tiny_model_dir, data, out, "--sae", str(sae_dir), "--max-steps", "10", "--seed", "7"
    )
    with pytest.raises(SystemExit, match="started with other options .*seed: 42 -> 7"):
        example.run(other)


def test_listed_queries_are_kept_out_of_the_training_rows(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    listed = tmp_path / "evaluation-queries.txt"
    listed.write_text(f"  {rows[0]['anc']}\n\n{rows[3]['anc']}\nnot a training query\n", encoding="utf-8")
    args = arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out", "--exclude-queries", str(listed))

    kept = example.training_rows(rows, args)
    everything = example.training_rows(rows, arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "out"))

    dropped = {rows[0]["anc"], rows[3]["anc"]}
    assert not dropped & set(kept["anchor"]) and dropped <= set(everything["anchor"])
    assert kept["anchor"] == [row["anc"] for row in rows if row["anc"] not in dropped][: len(kept)]
    assert len(kept) == len(everything)  # later rows fill the places of the dropped ones
    assert example.normalise_query(" ＡＢＣ　") == "ABC"


def test_diagnose_reports_before_training_and_can_stop_there(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    rows = [json.loads(line) for line in data[0].read_text(encoding="utf-8").splitlines()]
    scored = [{**row, "score.pos": 3.0, "score.neg": [0.5 - index for index in range(len(row["neg"]))]} for row in rows]
    train = tmp_path / "scored.jsonl"
    train.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in scored) + "\n", encoding="utf-8")
    extra = (
        *("--data-files", str(train)),
        *("--shift", "auto", "--fan-out", "4", "--loss-scale", "0.3"),
        *("--positive-score-column", "score.pos", "--negative-score-column", "score.neg", "--distill-weight", "1"),
        *("--diagnose", "8", "--diagnose-only"),
    )

    result = example.run(arguments(example, "vocab", tiny_mlm_dir, data, tmp_path / "out", *extra))

    report = result["diagnostics"]
    assert set(report) == {"rows", "head", "projection", "logits", "contrastive", "teacher"} and report["rows"] == 8
    assert report["projection"]["tied"] is True and report["projection"]["mean_row_norm"] > 0
    assert "0.3" in report["contrastive"]["scales"] and report["contrastive"]["batch_size"] == 8
    assert report["logits"]["shift"] == pytest.approx(
        json.loads((tmp_path / "out" / "diagnostics.json").read_text())["logits"]["shift"]
    )
    assert report["teacher"]["margin_quantiles"]["0.5"] == pytest.approx(2.5)  # 3.0 against the best negative, 0.5
    assert not (tmp_path / "out" / "results.json").exists() and not (tmp_path / "out" / "model").exists()
    with pytest.raises(SystemExit, match="--diagnose ROWS"):
        example.run(arguments(example, "mlm", tiny_mlm_dir, data, tmp_path / "x", "--diagnose-only"))


def test_pre_training_on_pairs_gives_a_model_that_fine_tuning_starts_from(
    example: ModuleType, tiny_mlm_dir: Path, data: tuple[Path, Path], tmp_path: Path
) -> None:
    recipes = RECIPE_DIR
    small = ("--max-steps", "3", "--batch-size", "8", "--mini-batch-size", "4", "--max-seq-length", "32")
    pairs = arguments(
        example, "vocab", tiny_mlm_dir, data, tmp_path / "cpt", f"@{recipes / 'sparseup-cpt.args'}", *small
    )

    pretrained = example.run(pairs)
    dataset = example.training_rows([json.loads(line) for line in data[0].read_text().splitlines()], pairs)
    tuned = example.run(
        arguments(
            example,
            "vocab",
            tmp_path / "cpt" / "model",
            data,
            tmp_path / "tuned",
            f"@{recipes / 'sparseup-v1.args'}",
            *("--negatives", "2", *small),
        )
    )

    assert pairs.negatives == 0 and dataset.column_names == ["anchor", "positive"]
    assert pretrained["head_config"]["fan_out"] == 12 and len(pretrained["train_log"]) > 0
    assert tuned["head_config"]["fold"] is True and 0 <= tuned["after"]["reranking"]["caps"]["full"]["ndcg@10"] <= 1
