"""Answer-level evaluation: parsing, sampling and metrics, on hand-made inputs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from answer_metrics import agreement, final_labels, flip_estimate, passes  # noqa: E402
from review_claims import needs_extra, parse_key  # noqa: E402

from src.answers import (CITED, LABELLED_BEFORE_AMENDMENT, OTHER, UNSUPPORTED,  # noqa: E402
                         allocate, build_claims, citations, claim_metrics, draw_sample,
                         fully_grounded, human_under_both, llm_amended, paragraph_citations,
                         read_answers, read_jsonl, read_passages, split_sentences)

ROOT = Path(__file__).resolve().parents[1]


def test_split_keeps_lines_list_numbers_and_decimals():
    text = "It rose from 0.44 to 0.90 [Passage 1]. It is fast.\n\n1. **A**: one. Two.\n- Three."
    assert split_sentences(text) == ["It rose from 0.44 to 0.90 [Passage 1].", "It is fast.",
                                     "1. **A**: one.", "Two.", "- Three."]


def test_citations_are_those_of_the_sentence():
    assert citations("x [Passage 3][Passage 1], [Passage 3].") == [1, 3]
    assert citations("no marker") == []


ANSWERS = {"q01": {"answer": "A is B. C is D [Passage 2].", "previews": [None, None]},
           "q02": {"answer": "I don't have enough information in the provided documents.",
                   "previews": []}}
SEGMENTS = [{"question_id": "q01", "sentence": 1, "kind": "claims", "claims": ["A is B."]},
            {"question_id": "q01", "sentence": 2, "kind": "claims",
             "claims": ["C is D.", "D exists."]}]


def test_build_claims_takes_citations_per_sentence_and_skips_abstentions():
    got = build_claims(ANSWERS, SEGMENTS)
    assert [(c["claim_id"], c["citations"]) for c in got] == [
        ("q01-c01", []), ("q01-c02", [2]), ("q01-c03", [2])]


@pytest.mark.parametrize("segments", [
    SEGMENTS[:1],                                              # a sentence left out
    SEGMENTS + [SEGMENTS[0]],                                  # twice
    SEGMENTS + [{"question_id": "q01", "sentence": 3, "kind": "framing", "claims": []}],
    [SEGMENTS[0], {**SEGMENTS[1], "kind": "coverage"}],        # claims on a non-claim
])
def test_build_claims_rejects_incomplete_or_inconsistent_segmentation(segments):
    with pytest.raises(ValueError):
        build_claims(ANSWERS, segments)


def test_committed_claims_match_the_committed_segmentation(monkeypatch):
    monkeypatch.chdir(ROOT)
    answers = read_answers()
    read_passages(answers)          # raises if any passage text differs from the results
    assert build_claims(answers, read_jsonl("eval/answers/segments.jsonl")) \
        == read_jsonl("eval/answers/claims.jsonl")


def sizes(cited, other, unsupported):
    return {("answerable", CITED): cited, ("answerable", OTHER): other,
            ("answerable", UNSUPPORTED): unsupported}


def test_allocation_hits_targets_or_takes_a_short_label_whole():
    assert allocate(sizes(80, 30, 20)) == sizes(13, 13, 14)
    got = allocate(sizes(80, 30, 4))
    assert got[("answerable", UNSUPPORTED)] == 4 and sum(got.values()) == 40
    assert allocate(sizes(5, 3, 2)) == sizes(5, 3, 2)


def test_allocation_gives_every_non_empty_type_at_least_one():
    got = allocate({("answerable", CITED): 90, ("partial", CITED): 1,
                    ("answerable", UNSUPPORTED): 20, ("answerable", OTHER): 20})
    assert got[("partial", CITED)] == 1 and sum(got.values()) == 40


def test_sample_is_deterministic_and_has_40_distinct_claims():
    claims = [{"claim_id": f"c{i}", "question_id": "q01"} for i in range(100)]
    llm = {c["claim_id"]: (CITED, OTHER, UNSUPPORTED)[i % 3] for i, c in enumerate(claims)}
    first = draw_sample(claims, llm, {"q01": "answerable"})
    assert first == draw_sample(claims, llm, {"q01": "answerable"})
    assert len(set(first)) == 40


def claim(cid, q, cites):
    return {"claim_id": cid, "question_id": q, "citations": cites}


def test_claim_metrics_and_fully_grounded():
    claims = [claim("a", "q1", [1]), claim("b", "q1", [2]), claim("c", "q2", [1]),
              claim("d", "q2", [])]
    labels = {"a": CITED, "b": CITED, "c": UNSUPPORTED, "d": OTHER}
    m = claim_metrics(claims, labels)
    assert (m["claim_support_rate"], m["citation_precision"], m["uncited_claim_rate"]) \
        == (0.75, pytest.approx(2 / 3), 0.25)
    assert fully_grounded(claims, labels) == (["q1"], 2)


def test_agreement_separates_the_two_kappas():
    human = [CITED, OTHER, UNSUPPORTED, UNSUPPORTED]
    llm = [OTHER, CITED, UNSUPPORTED, UNSUPPORTED]
    a = agreement(human, llm)
    assert a["kappa_supported"] == 1.0 and a["raw_3class"] == 0.5
    assert a["kappa_cited"] < 0
    assert passes(a["kappa_supported"]) and not passes(a["kappa_cited"]) and not passes(None)


def row(cid, llm, human=""):
    return {"claim_id": cid, "llm_label": llm, "human_label": human}


def test_final_labels_use_the_owner_inside_the_sample_only():
    labels, source = final_labels([row("a", CITED, OTHER), row("b", CITED)], {"a"})
    assert labels == {"a": OTHER, "b": CITED} and source == {"a": "human", "b": "llm"}
    with pytest.raises(ValueError):
        final_labels([row("a", CITED)], {"a"})
    with pytest.raises(ValueError):
        final_labels([row("a", CITED, CITED)], set())


def test_flip_estimate_is_exact_on_a_census_and_needs_every_stratum():
    rows = [row("a", CITED, UNSUPPORTED), row("b", CITED, CITED)]
    qtype = {"a": "answerable", "b": "answerable"}
    assert flip_estimate(rows, {"a", "b"}, qtype) == (1.0, 1.0, 1.0)
    assert flip_estimate(rows + [row("c", OTHER)], {"a", "b"},
                         {**qtype, "c": "partial"}) is None


def test_review_keys():
    assert parse_key("c", True) == (CITED, "")
    assert parse_key("c", False) == (None, None)
    assert parse_key("n not there", False) == (UNSUPPORTED, "not there")
    assert parse_key("x", True) == (None, None)


# ---- amendment 1: paragraph-level citations

def test_paragraph_rule_reaches_back_to_the_previous_marker_only():
    text = "A. B [Passage 1]. C. D [Passage 2]. E.\n- F."
    assert paragraph_citations(text) == [[1], [1], [2], [2], [], []]


def amended(registered, new):
    return {"claim_id": "x", "citations": registered, "citations_amended": new}


def test_amendment_never_changes_supported_versus_not():
    changed = amended([], [1])
    assert llm_amended(changed, UNSUPPORTED, {"x": "yes"}) == UNSUPPORTED
    assert llm_amended(changed, OTHER, {"x": "yes"}) == CITED
    assert llm_amended(changed, OTHER, {"x": "no"}) == OTHER
    assert llm_amended(amended([1], [1]), CITED, {}) == CITED


def test_human_label_under_both_rules():
    changed = amended([], [1])
    # labelled after the amendment: "cited" cannot count under the registered rule
    assert human_under_both(changed, CITED, False, {}) == (OTHER, CITED)
    assert human_under_both(changed, OTHER, False, {}) == (OTHER, OTHER)
    # labelled before it: the extra answer decides the amended label only
    assert human_under_both(changed, OTHER, True, {"x": "yes"}) == (OTHER, CITED)
    assert human_under_both(changed, UNSUPPORTED, True, {}) == (UNSUPPORTED, UNSUPPORTED)
    assert human_under_both(amended([2], [2]), CITED, False, {}) == (CITED, CITED)


def test_extra_question_only_for_an_earlier_supported_label():
    claim = {**amended([], [1]), "claim_id": LABELLED_BEFORE_AMENDMENT[0]}
    assert needs_extra(claim, {"human_label": OTHER})
    assert not needs_extra(claim, {"human_label": UNSUPPORTED})
    assert not needs_extra(claim, {"human_label": ""})
    assert not needs_extra({**claim, "claim_id": "q99-c01"}, {"human_label": OTHER})
