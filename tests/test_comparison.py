"""The comparison must pair queries, average seeds and give honest intervals."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import apis
import pytest
import torch


@pytest.fixture(scope="module")
def compare_runs() -> SimpleNamespace:
    return apis.run_comparison()


def _result(values: dict[str, float], *, trained: bool = False) -> dict:
    evaluation = {
        "reranking": {"per_query": {"full": {query: {"ndcg@10": value} for query, value in values.items()}}},
        "retrieval": {"set": {"per_query": {"8/8": {query: {"recall@100": value} for query, value in values.items()}}}},
    }
    return {"before": {}, "after": evaluation} if trained else evaluation


def test_a_constant_shift_is_detected_and_its_interval_is_tight(compare_runs: SimpleNamespace) -> None:
    torch.manual_seed(0)
    base = {f"q{i}": float(value) for i, value in enumerate(torch.rand(200))}
    better = {query: value + 0.05 for query, value in base.items()}

    result = compare_runs.compare([base], [better], resamples=2000)

    assert result["difference"] == pytest.approx(0.05)
    assert result["ci_low"] == pytest.approx(0.05) and result["ci_high"] == pytest.approx(0.05)
    assert result["p_value"] == pytest.approx(1 / 2001) and result["b_better"] == 200


def test_noise_without_an_effect_is_not_significant(compare_runs: SimpleNamespace) -> None:
    generator = torch.Generator().manual_seed(1)
    a = {f"q{i}": float(value) for i, value in enumerate(torch.rand(300, generator=generator))}
    b = {f"q{i}": float(value) for i, value in enumerate(torch.rand(300, generator=generator))}

    result = compare_runs.compare([a], [b], resamples=4000, seed=42)

    assert result["ci_low"] < result["difference"] < result["ci_high"]
    assert result["ci_low"] < 0 < result["ci_high"] and result["p_value"] > 0.05
    assert result == compare_runs.compare([a], [b], resamples=4000, seed=42)  # reproducible
    assert result["resample"] == "queries" and result["run_std_a"] == 0.0  # one run each: nothing else to draw
    with pytest.raises(ValueError, match="no query"):
        compare_runs.compare([{"x": 1.0}], [{"y": 1.0}])


def test_the_interval_widens_with_the_spread_between_seeds(compare_runs: SimpleNamespace) -> None:
    generator = torch.Generator().manual_seed(2)
    noise = torch.rand(400, generator=generator)
    base = {f"q{i}": float(value) for i, value in enumerate(noise)}
    # Three seeds of arm b sit at +0.00, +0.05 and +0.10: the seed decides more than the queries do.
    seeds = [{query: value + shift for query, value in base.items()} for shift in (0.0, 0.05, 0.10)]

    fixed = compare_runs.compare([base], seeds, resample="queries", resamples=3000)
    drawn = compare_runs.compare([base], seeds, resample="runs-and-queries", resamples=3000)

    assert fixed["difference"] == drawn["difference"] == pytest.approx(0.05)
    assert fixed["ci_high"] - fixed["ci_low"] == pytest.approx(0.0, abs=1e-9)  # the queries agree exactly
    assert drawn["ci_low"] == pytest.approx(0.0, abs=1e-9) and drawn["ci_high"] == pytest.approx(0.10)
    assert drawn["run_means_b"] == pytest.approx([float(noise.double().mean()) + s for s in (0.0, 0.05, 0.10)])
    assert drawn["run_std_b"] == pytest.approx(0.05) and drawn["resample"] == "runs-and-queries"
    with pytest.raises(ValueError, match="Unknown resample"):
        compare_runs.compare([base], seeds, resample="seeds")


def test_runs_are_read_averaged_over_seeds_and_paired(compare_runs: SimpleNamespace, tmp_path: Path) -> None:
    files = {}
    for name, values in {
        "a1": {"q1": 0.2, "q2": 0.4, "q3": 1.0},
        "a2": {"q1": 0.4, "q2": 0.6},
        "b1": {"q1": 0.5, "q2": 0.5, "q3": 0.0},
    }.items():
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(_result(values, trained=name == "a2")), encoding="utf-8")

    args = compare_runs.build_parser().parse_args(
        [
            *("--a", str(files["a1"]), str(files["a2"])),
            *("--b", str(files["b1"])),
            *("--resamples", "500"),
            *("--out", str(tmp_path / "comparison.json")),
        ]
    )
    result = compare_runs.run(args)

    assert (result["runs_a"], result["runs_b"], result["queries"], result["queries_dropped"]) == (2, 1, 2, 1)
    assert result["mean_a"] == pytest.approx(0.4) and result["mean_b"] == pytest.approx(0.5)
    assert json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))["difference"] == pytest.approx(0.1)

    retrieval = compare_runs.per_query(
        _result({"q1": 0.3}), task="retrieval/set", cap="8/8", metric="recall@100", stage="after"
    )
    assert retrieval == {"q1": 0.3}
    with pytest.raises(KeyError, match="cap"):
        compare_runs.per_query(_result({"q1": 0.3}), task="reranking", cap="4/4", metric="ndcg@10", stage="after")
    with pytest.raises(KeyError, match="retrieval/other"):
        compare_runs.per_query(_result({"q1": 0.3}), task="retrieval/other", cap="8/8", metric="x", stage="after")


def test_strata_compare_within_each_group_and_the_rest(compare_runs: SimpleNamespace, tmp_path: Path) -> None:
    base = {f"q{i}": 0.5 for i in range(40)}
    shifted = {query: value + (0.2 if int(query[1:]) < 10 else 0.0) for query, value in base.items()}
    for name, values in (("a", base), ("b", shifted)):
        (tmp_path / f"{name}.json").write_text(json.dumps(_result(values)), encoding="utf-8")
    (tmp_path / "strata.json").write_text(json.dumps({"hard": [f"q{i}" for i in range(10)] + ["absent"]}))

    files = ["--a", str(tmp_path / "a.json"), "--b", str(tmp_path / "b.json")]
    args = compare_runs.build_parser().parse_args(
        [*files, "--resamples", "200", "--strata", str(tmp_path / "strata.json")]
    )
    result = compare_runs.run(args)

    assert result["queries"] == 40 and result["difference"] == pytest.approx(0.05)
    assert result["strata"]["hard"]["queries"] == 10
    assert result["strata"]["hard"]["difference"] == pytest.approx(0.2)
    assert result["strata"]["hard"]["b_better"] == 10
    assert result["strata"]["others"]["queries"] == 30
    assert result["strata"]["others"]["difference"] == pytest.approx(0.0)


def test_strata_report_an_empty_group_and_refuse_the_name_others(compare_runs: SimpleNamespace, tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / f"{name}.json").write_text(json.dumps(_result({"q0": 0.1, "q1": 0.2})), encoding="utf-8")
    files = ["--a", str(tmp_path / "a.json"), "--b", str(tmp_path / "b.json"), "--resamples", "50"]

    (tmp_path / "none.json").write_text(json.dumps({"absent": ["x"]}))
    result = compare_runs.run(compare_runs.build_parser().parse_args([*files, "--strata", str(tmp_path / "none.json")]))
    assert result["strata"]["absent"] == {"queries": 0}

    (tmp_path / "bad.json").write_text(json.dumps({"others": ["q0"]}))
    with pytest.raises(ValueError, match="others"):
        compare_runs.run(compare_runs.build_parser().parse_args([*files, "--strata", str(tmp_path / "bad.json")]))
