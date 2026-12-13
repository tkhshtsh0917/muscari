"""The data steps of the published models, on a few hand-made rows: what each draw keeps, drops and repeats."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from muscari_ja_data import assemble, leaks, main, mine, paired, revisions, sources, teacher, texts  # noqa: E402


def test_texts_compare_after_width_case_and_spacing_and_find_a_piece_inside_another() -> None:
    document = "あ" * 30 + "ＡＢＣ" + "い" * 60

    assert texts.normalise(" ＡＢｃ  de ") == "abcde"
    assert len(texts.anchors(document)) == 2 and texts.anchors("short text") == ["shorttext"]
    assert texts.contains_anchor("title " + document + " tail", set(texts.anchors(document)))
    assert not texts.contains_anchor("う" * 200, set(texts.anchors(document)))


def test_rows_are_taken_by_their_position_over_several_files(tmp_path: Path) -> None:
    pq.write_table(pa.table({"a": [0, 1, 2]}), tmp_path / "0.parquet")
    pq.write_table(pa.table({"a": [3, 4]}), tmp_path / "1.parquet")

    assert texts.count_rows(tmp_path) == 5
    assert texts.take_rows(tmp_path, ["a"], {1, 3, 4}) == {1: {"a": 1}, 3: {"a": 3}, 4: {"a": 4}}


def keys_file(tmp_path: Path) -> Path:
    keys = {"test": {"queries": [texts.normalise("A Test Question")], "documents": texts.anchors("x" * 100)}}
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(keys), encoding="utf-8")
    return path


def test_a_row_touching_a_set_by_its_question_or_its_positive_is_dropped_and_counted(tmp_path: Path) -> None:
    check = leaks.Leaks(keys_file(tmp_path))

    assert check.touches("a test question", "anything")
    assert check.touches("other", "title " + "x" * 100)
    assert not check.touches("other", "y" * 100)
    assert check.dropped == {"test: question": 1, "test: positive": 1}


def test_mined_sources_keep_the_first_usable_questions_once_and_pool_the_rest(tmp_path: Path) -> None:
    candidates = [
        ("question one", "a positive of twenty chars"),
        ("Question  ONE", "another positive of twenty"),  # the same question after normalisation
        ("abc", "too short a question here"),
        ("a test question", "would leak through the question"),
        ("question two", "a positive of twenty chars too"),
    ]
    pairs, pool = sources.mined_source("mqa", candidates, leaks.Leaks(keys_file(tmp_path)))

    assert [pair["anc"] for pair in pairs] == ["question one", "question two"]
    assert pool[:2] == ["a positive of twenty chars", "a positive of twenty chars too"]
    assert set(pool[2:]) == {
        "another positive of twenty",
        "too short a question here",
        "would leak through the question",
    }


def scored_row(scores: list[float], positive_score: float = 5.0) -> dict[str, object]:
    negatives = [f"negative {index}" for index in range(len(scores))]
    return {"anc": "q", "pos": "p", "neg": negatives, "neg_scores": scores, "pos_score": positive_score}


def test_the_filter_drops_negatives_the_teacher_rates_as_answers() -> None:
    row = scored_row([-3.0, -2.0, 0.5, -1.0, 6.0, -4.0])

    kept = assemble.with_four(row, random.Random(0), filtered=True)
    assert kept is not None and set(kept["neg"]) == {"negative 0", "negative 1", "negative 3", "negative 5"}
    assert assemble.with_four(scored_row([-3.0, -2.0, 0.5]), random.Random(0), filtered=False) is None


def test_the_mixture_keeps_the_proportions_of_the_sources() -> None:
    sources_rows = {name: [{"source": name}] * 1_000 for name in assemble.PARTS}
    sources_rows["mqa"] = sources_rows["mqa"][:300]  # the scarcest source sets the unit

    counts = {name: sum(row["source"] == name for row in assemble.mixed(sources_rows)) for name in assemble.PARTS}
    assert counts == {"ft7": 400, "mqa": 300, "jfwir": 300}


def test_paired_replaces_a_failing_negative_in_its_place_without_repeating_one() -> None:
    row = scored_row([-3.0, 1.0, -2.0, -1.0, -5.0, -6.0])
    chosen = [paired.instance(f"negative {index}", score) for index, score in enumerate([-3.0, 1.0, -2.0, -1.0])]
    key = paired.digest("q", "p")

    new = paired.filtered_negatives(key, chosen, row)
    assert new is not None and new == paired.filtered_negatives(key, chosen, row)
    assert [text for text, _ in new][::2] == ["negative 0", "negative 2"] and new[3][0] == "negative 3"
    assert new[1][0] in {"negative 4", "negative 5"} and len({text for text, _ in new}) == 4
    assert paired.filtered_negatives(key, chosen[:1] + chosen[2:], row) is None
    with pytest.raises(ValueError):
        paired.filtered_negatives(key, chosen, scored_row([-3.0, 1.0, -2.0, 2.0]))


def test_the_teacher_scores_each_pair_once_in_an_order_that_does_not_depend_on_the_rows(tmp_path: Path) -> None:
    rows = [{"anc": "q1", "pos": "pp", "neg": ["n", "pp"]}, {"anc": "q2", "pos": "p", "neg": ["n"]}]
    pairs = teacher.distinct_pairs(pa.Table.from_pylist(rows))

    assert pairs == teacher.distinct_pairs(pa.Table.from_pylist(rows[::-1]))
    assert pairs == [("q1", "pp"), ("q1", "n"), ("q2", "n"), ("q2", "p")]
    teacher.check_same_pairs(tmp_path, pairs, "model", 512)
    with pytest.raises(SystemExit):
        teacher.check_same_pairs(tmp_path, pairs[:-1], "model", 512)


def test_mining_never_draws_the_positive_and_draws_the_same_on_a_second_run() -> None:
    pool = ["positive", "a", "b", "c", "d"]
    ranked = [[0, 1, 2, 3, 4], [4, 3]]

    negatives = mine.draw_negatives(["positive", "zzz"], ranked, pool, keep=3)
    assert negatives == mine.draw_negatives(["positive", "zzz"], ranked, pool, keep=3)
    assert "positive" not in negatives[0] and len(negatives[0]) == 3 and sorted(negatives[1]) == ["c", "d"]


def test_every_step_refuses_to_overwrite_and_an_unknown_step_stops(tmp_path: Path) -> None:
    (tmp_path / "mixed.parquet").touch()
    with pytest.raises(SystemExit):
        main(["assemble", str(tmp_path), "a", "b", "c"])
    with pytest.raises(SystemExit):
        main(["no-such-step"])
    with pytest.raises(SystemExit):
        main(["fetch", str(tmp_path), "--only", "no/such-repository"])


def test_every_repository_is_pinned_to_a_full_commit() -> None:
    assert all(revisions.is_commit(repository.revision) for repository in revisions.REPOSITORIES)


@pytest.mark.parametrize("head", ["sae", "vocab"])
def test_the_pilot_recipes_parse_to_the_settings_of_the_pilot_runs(head: str) -> None:
    pytest.importorskip("sentence_transformers")
    from train_retriever.options import build_parser

    recipe = Path(__file__).resolve().parents[1] / f"examples/muscari_ja_data/pilot-{head}.args"
    places = ["--model", "m", "--data-files", "d.parquet", "--seed", "43", "--out-dir", "o"]
    args = build_parser().parse_args([f"@{recipe}", *places, *(["--sae", "s"] if head == "sae" else [])])

    assert (args.head, args.max_steps, args.batch_size, args.mini_batch_size) == (head, 2000, 16, 8)
    assert (args.negatives, args.max_seq_length, args.learning_rate, args.loss_scale) == (4, 256, 2e-5, 0.2)
    assert args.query_prompt == texts.QUERY_PROMPT and args.document_prompt == texts.DOCUMENT_PROMPT
    if head == "sae":
        assert len(args.sae_masked_latents) == 27 and args.regularizer_weight == 3e-3
    else:
        assert (args.shift, args.fan_out, args.regularizer_weight) == ("auto", 16, 3.33e-5)
