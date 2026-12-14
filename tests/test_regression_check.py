"""The pass/fail rules of scripts/check_regression.py, on small hand-made inputs."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from check_regression import (metric_failures, not_answerable_increases,  # noqa: E402
                              passage_differences, unlabelled_top10)

KEY = ("answerable", "precision", "5")


def line(qid, ids):
    return {"question_id": qid, "n_final": len(ids), "final": [{"chunk_id": c} for c in ids]}


def test_drop_within_tolerance_passes_and_larger_drop_fails():
    assert metric_failures({KEY: 0.600}, {KEY: 0.595}) == []
    assert metric_failures({KEY: 0.600}, {KEY: 0.700}) == []
    assert len(metric_failures({KEY: 0.600}, {KEY: 0.5949})) == 1


def test_metric_that_became_undefined_fails():
    assert len(metric_failures({KEY: 0.6}, {})) == 1


def test_unlabelled_passage_counts_only_in_the_top_10():
    ids = [f"c{i}" for i in range(11)]
    labels = {"q01": {c: 0 for c in ids[:10]}}
    assert unlabelled_top10([line("q01", ids)], labels) == []
    del labels["q01"]["c3"]
    assert unlabelled_top10([line("q01", ids)], labels) == ["q01 rank 4: unlabelled chunk c3"]


def test_more_passages_fail_only_for_not_answerable_questions():
    questions = {"q01": {"type": "not_answerable"}, "q02": {"type": "answerable"}}
    old = [line("q01", ["a"]), line("q02", ["a"])]
    new = [line("q01", ["a", "b"]), line("q02", ["a", "b"])]
    assert not_answerable_increases(new, old, questions) == ["q01: 1 -> 2 passages to the LLM"]
    assert not_answerable_increases(old, new, questions) == []


def test_passage_differences_reports_swaps_and_replacements():
    old = [line("q01", ["a", "b"]), line("q02", ["a"]), line("q03", ["a"])]
    new = [line("q01", ["b", "a"]), line("q02", ["c"]), line("q03", ["a"])]
    assert passage_differences(new, old) == [
        "q01: same passages, new order", "q02: removed ['a'], added ['c']"]
