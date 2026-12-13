"""final_label rules and binary-gain nDCG, on made-up rows."""
import math
import os
import sys

import pytest

from src.metrics import binary_kappa, binary_ndcg_at_k

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

from finalize_labels import fill_final_labels  # noqa: E402


def row(cid, llm, human="", final=""):
    return {"question_id": "q01", "chunk_id": cid, "llm_label": llm, "human_label": human,
            "final_label": final, "label_source": "human" if human else ""}


def setup(adjudicated="2"):
    # a: agree, b: disagreement, c: outside the sample
    rows = [row("a", "0", "0"), row("b", "2", "1", adjudicated), row("c", "1")]
    sample = [("q01", "a"), ("q01", "b")]
    agreement = {"threshold_met": True, "n": 2,
                 "binary_kappa_lenient": binary_kappa([0, 1], [0, 2])}
    return rows, sample, agreement


def test_fill_rules_and_rerun_is_a_no_op():
    rows, sample, agreement = setup()
    counts = fill_final_labels(rows, sample, agreement)
    assert counts == {"human": 2, "llm": 1, "adjudicated": 1}
    assert [(r["final_label"], r["label_source"]) for r in rows] == \
        [("0", "human"), ("2", "human"), ("1", "llm")]
    assert [r["human_label"] for r in rows] == ["0", "1", ""]
    before = [dict(r) for r in rows]
    fill_final_labels(rows, sample, agreement)
    assert rows == before


@pytest.mark.parametrize("break_it,message", [
    (lambda rows, a: rows[1].update(final_label=""), "adjudication not finished"),
    (lambda rows, a: rows[0].update(human_label=""), "blind pass not finished"),
    (lambda rows, a: rows[0].update(human_label="1"), "does not match"),
    (lambda rows, a: rows[2].update(final_label="0"), "already has final_label"),
    (lambda rows, a: a.update(threshold_met=False), "threshold not met"),
])
def test_refuses_and_changes_nothing(break_it, message):
    rows, sample, agreement = setup()
    break_it(rows, agreement)
    before = [dict(r) for r in rows]
    with pytest.raises(ValueError, match=message):
        fill_final_labels(rows, sample, agreement)
    assert rows == before


def test_binary_ndcg_hand_computed():
    # Grades a=1, b=2, c=0, x=2 become a=1, b=1, c=0, x=1.
    # DCG@3 of a, b, c = 1 + 1/log2(3); ideal (three relevant) = 1 + 1/log2(3) + 1/2.
    labels = {"a": 1, "b": 2, "c": 0, "x": 2}
    dcg = 1 + 1 / math.log2(3)
    assert binary_ndcg_at_k(["a", "b", "c"], labels, 3) == pytest.approx(dcg / (dcg + 0.5))
    assert binary_ndcg_at_k(["a"], {"a": 0}, 3) is None
