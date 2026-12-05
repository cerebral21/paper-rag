"""Metric functions on small examples computed by hand.

Shared example: the run returned a, b, c, d, e (in that order).
Judged pool for the question: a=1, b=2, c=0, x=2 (x was never retrieved).
d and e are unlabelled (count as non-relevant, but not as judged).

Lenient (grade >= 1) relevant in pool: a, b, x  -> 3
Strict  (grade == 2) relevant in pool: b, x     -> 2
"""
import math

import pytest

from src.metrics import (LENIENT, STRICT, dcg_at_k, is_abstention, judged_at_k,
                         mean_defined, mrr_at_k, ndcg_at_k, precision_at_k,
                         recall_at_k, returned_set_precision)

RANKED = ["a", "b", "c", "d", "e"]
LABELS = {"a": 1, "b": 2, "c": 0, "x": 2}


@pytest.mark.parametrize("k,lenient,strict", [
    (1, 1 / 1, 0 / 1),   # a
    (3, 2 / 3, 1 / 3),   # a, b relevant; strict only b
    (5, 2 / 5, 1 / 5),
    (10, 2 / 10, 1 / 10),  # fixed denominator k even though only 5 returned
])
def test_precision(k, lenient, strict):
    assert precision_at_k(RANKED, LABELS, k, LENIENT) == pytest.approx(lenient)
    assert precision_at_k(RANKED, LABELS, k, STRICT) == pytest.approx(strict)


@pytest.mark.parametrize("k,lenient,strict", [
    (1, 1 / 3, 0 / 2),
    (3, 2 / 3, 1 / 2),   # x is in the pool but never retrieved: pooled recall < 1
    (10, 2 / 3, 1 / 2),
])
def test_pooled_recall(k, lenient, strict):
    assert recall_at_k(RANKED, LABELS, k, LENIENT) == pytest.approx(lenient)
    assert recall_at_k(RANKED, LABELS, k, STRICT) == pytest.approx(strict)


def test_mrr():
    assert mrr_at_k(RANKED, LABELS, 10, LENIENT) == 1.0   # a at rank 1
    assert mrr_at_k(RANKED, LABELS, 10, STRICT) == 0.5    # b at rank 2
    assert mrr_at_k(RANKED, LABELS, 1, STRICT) == 0.0     # b outside top 1
    assert mrr_at_k(["c", "d"], LABELS, 10, LENIENT) == 0.0


def test_ndcg_hand_computed():
    # DCG@3 of run: gains (2^g - 1) = a:1, b:3, c:0
    #   1/log2(2) + 3/log2(3) + 0 = 1 + 1.892789... = 2.892789...
    # Ideal from the whole pool, grades sorted [2, 2, 1, 0] -> gains 3, 3, 1
    #   3/1 + 3/log2(3) + 1/log2(4) = 3 + 1.892789... + 0.5 = 5.392789...  -> nDCG@3 = 0.536418...
    dcg = 1 + 3 / math.log2(3)
    idcg = 3 + 3 / math.log2(3) + 0.5
    assert dcg_at_k([1, 2, 0], 3) == pytest.approx(dcg)   # takes grades, not gains
    assert ndcg_at_k(RANKED, LABELS, 3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, LABELS, 3) == pytest.approx(0.536418, abs=1e-6)


def test_ndcg_ideal_uses_whole_pool_not_just_retrieved():
    # The run retrieved only "a" (grade 1). The pool also has "b" (grade 2),
    # which the run missed. Correct: ideal@2 from pool [2, 1] = 3 + 1/log2(3).
    # Wrong version (ideal from the retrieved passages only) would give 1.0.
    labels = {"a": 1, "b": 2}
    correct = 1.0 / (3 + 1 / math.log2(3))
    got = ndcg_at_k(["a"], labels, 2)
    assert got == pytest.approx(correct)          # ~0.2754
    assert got != pytest.approx(1.0)


def test_ndcg_perfect_and_unlabelled():
    assert ndcg_at_k(["b", "x", "a"], LABELS, 3) == pytest.approx(1.0)
    # unlabelled passages contribute zero gain
    assert ndcg_at_k(["d", "e"], LABELS, 2) == 0.0


def test_undefined_when_pool_has_no_relevant():
    labels = {"a": 0, "b": 0}
    assert recall_at_k(["a"], labels, 3) is None
    assert mrr_at_k(["a"], labels, 3) is None
    assert ndcg_at_k(["a"], labels, 3) is None
    assert precision_at_k(["a"], labels, 3) == 0.0     # precision stays defined
    # strict undefined while lenient defined
    assert recall_at_k(RANKED, {"a": 1}, 3, STRICT) is None
    assert recall_at_k(RANKED, {"a": 1}, 3, LENIENT) == 1.0


def test_judged_at_k():
    assert judged_at_k(RANKED, LABELS, 3) == 1.0          # a, b, c all labelled
    assert judged_at_k(RANKED, LABELS, 5) == pytest.approx(3 / 5)
    assert judged_at_k(RANKED, LABELS, 10) == pytest.approx(3 / 5)  # over what was returned
    assert judged_at_k([], LABELS, 10) is None


def test_returned_set_precision():
    assert returned_set_precision(["a", "b", "c"], LABELS, LENIENT) == pytest.approx(2 / 3)
    assert returned_set_precision(["a", "b", "c"], LABELS, STRICT) == pytest.approx(1 / 3)
    assert returned_set_precision(["d"], LABELS) == 0.0   # unlabelled = not relevant
    assert returned_set_precision([], LABELS) is None     # abstained: undefined


def test_mean_defined():
    assert mean_defined([None, 1.0, 0.0]) == (0.5, 2)
    assert mean_defined([None, None]) == (None, 0)


def test_is_abstention():
    fixed = ("I don't have enough information in the provided documents to answer "
             "this question. No relevant passages were found.")
    llm = "I don't have enough information in the provided documents to answer this question."
    partial = ("The provided documents mention X but do not provide a detailed "
               "explanation. However, the provided documents do not discuss Y.")
    assert is_abstention(fixed)
    assert is_abstention("  \n" + llm)
    assert not is_abstention(partial)
