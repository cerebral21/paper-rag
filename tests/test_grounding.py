"""Phase 5 logic on small hand-made examples. No LLM."""
import pytest

from src.answers import CITED, OTHER, UNSUPPORTED
from src.grounding import (build_item_claims, build_items, build_units, decide, draw_sample,
                           guardrails, paired, question_outcomes, sign_test, summarise,
                           variant_claims)
from src.metrics import ABSTENTION_PREFIX


def answers(q1, q2):
    return {"q01": {"answer": q1}, "q02": {"answer": q2}}


VARIANT_ANSWERS = {"v0": answers("A [Passage 1].", ABSTENTION_PREFIX + "."),
                   "v1": answers("B. C [Passage 2].", ABSTENTION_PREFIX + "."),
                   "v2": answers("B. C [Passage 2].", "D [Passage 1].")}


def tagged(items):
    """Every sentence is one claim: its first letter."""
    return [{"item_id": i["item_id"], "sentence": n, "kind": "claims", "claims": [s[0]]}
            for i in items
            for n, s in enumerate(i["answer"].split(". "), 1)]


def test_identical_answers_are_one_item_and_abstentions_none():
    items, membership = build_items(VARIANT_ANSWERS)
    assert len(items) == 3
    by = {(m["variant"], m["question_id"]): m["item_id"] for m in membership}
    assert by["v1", "q01"] == by["v2", "q01"] != by["v0", "q01"]
    assert by["v0", "q02"] == by["v1", "q02"] == ""
    assert [i["item_id"] for i in items] == ["i001", "i002", "i003"]
    assert build_items(VARIANT_ANSWERS) == (items, membership)


def test_claims_use_the_amended_citations_and_units_are_distinct():
    items, membership = build_items(VARIANT_ANSWERS)
    claims = build_item_claims(items, {"q01": 2, "q02": 1}, tagged(items))
    units, claims = build_units(claims)
    assert len(units) == len(claims) == 4
    v1 = variant_claims("v1", membership, claims)
    assert sorted(c["claim"] for c in v1) == ["B", "C"]
    assert [c["citations"] for c in v1] == [[2], [2]]   # the marker reaches back
    assert {c["unit_id"] for c in v1} <= {c["unit_id"] for c in
                                          variant_claims("v2", membership, claims)}


def test_sample_takes_each_variants_share_without_repeats():
    membership, claims = [], []
    for v in ("v0", "v1", "v2"):
        for q in range(20):
            item = f"{v}-{q}"
            membership.append({"variant": v, "question_id": f"q{q}", "item_id": item})
            claims.append({"item_id": item, "question_id": f"q{q}", "unit_id": f"u{v}{q}"})
    llm = {c["unit_id"]: (UNSUPPORTED, OTHER, CITED)[n % 3] for n, c in enumerate(claims)}
    qtype = {f"q{q}": "answerable" if q % 2 else "partial" for q in range(20)}
    picked = draw_sample(membership, claims, llm, qtype)
    assert len(picked) == len(set(picked)) == 30
    for v in ("v0", "v1", "v2"):
        mine = [u for u in picked if u.startswith(f"u{v}")]
        assert len(mine) == 10
        assert sorted(sum(llm[u] == lab for u in mine)
                      for lab in (UNSUPPORTED, OTHER, CITED)) == [3, 3, 4]
    assert draw_sample(membership, claims, llm, qtype) == picked


def test_summary_counts_abstention_as_zero_supported_claims():
    claims = [{"claim_id": "a", "question_id": "q1", "citations": [1]},
              {"claim_id": "b", "question_id": "q1", "citations": []}]
    labels = {"a": CITED, "b": UNSUPPORTED}
    qtype = {"q1": "answerable", "q2": "partial", "q3": "not_answerable"}
    s = summarise(claims, labels, {"q1": False, "q2": True, "q3": True}, qtype,
                  {"q1": False, "q2": False, "q3": False})
    assert (s["fully_grounded"], s["questions"], s["supported_per_answer"]) == (0, 2, 0.5)
    assert (s["correct_abstentions"], s["wrong_abstentions"], s["states_missing"]) == (1, 1, 0)
    assert question_outcomes(claims, labels) == {"q1": (False, 0.5)}


def summary(grounded, rate, supported=5.0, missing=4, wrong=0):
    return {"fully_grounded": grounded, "claim_support_rate": rate,
            "supported_per_answer": supported, "states_missing": missing,
            "correct_abstentions": 4, "not_answerable": 4, "wrong_abstentions": wrong}


COSTS = {"v0": 1.0, "v1": 1.0, "v2": 2.0}


@pytest.mark.parametrize("v1, v2, expected", [
    (summary(8, 0.9), summary(9, 0.9), "v2"),                  # most fully grounded
    (summary(8, 0.95), summary(8, 0.9), "v1"),                 # tie: support rate
    (summary(8, 0.9), summary(8, 0.9), "v1"),                  # still tied: cheaper
    (summary(8, 0.9, supported=3.7), summary(6, 0.9), "v2"),   # V1 says too little
    (summary(8, 0.9, missing=3), summary(9, 0.9, wrong=1), "v0"),
    (summary(4, 0.8), summary(3, 0.99), "v0"),                 # neither beats V0
    (summary(4, 0.81), summary(3, 0.99), "v1"),                # as many, higher rate
])
def test_decision_rule(v1, v2, expected):
    assert decide({"v0": summary(4, 0.8), "v1": v1, "v2": v2}, COSTS) == expected


def test_guardrail_floor_is_three_quarters_of_v0():
    control = summary(1, 0.5, supported=4.0)
    assert guardrails(summary(1, 0.5, supported=3.0), control)["supported_per_answer"]
    assert not guardrails(summary(1, 0.5, supported=2.99), control)["supported_per_answer"]


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(0.0625)
    assert sign_test(3, 3) == 1.0
    assert sign_test(8, 1) == pytest.approx(20 / 512)


def test_paired_leaves_out_missing_support_rates():
    x = paired({"q1": (True, 1.0), "q2": (False, 0.5)}, {"q1": (False, 1.0)}, ["q1", "q2", "q3"])
    g, r = x["fully_grounded"], x["claim_support_rate"]
    assert (g["wins"], g["ties"], g["losses"]) == (1, 2, 0)
    assert (r["wins"], r["ties"], r["losses"], r["left_out"]) == (0, 1, 0, 2)
