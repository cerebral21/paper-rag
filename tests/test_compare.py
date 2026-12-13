"""Paired summary and adjudication counts on made-up data."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

from adjudication_stats import adjudication_counts  # noqa: E402
from compare import paired_summary, percentile, sign_test_p  # noqa: E402


def test_percentile_interpolates():
    assert percentile([0.0, 1.0, 2.0, 3.0], 0.5) == 1.5
    assert percentile([0.0, 1.0, 2.0, 3.0], 1.0) == 3.0


def test_paired_summary_counts_and_mean():
    s = paired_summary([1.0, 0.5, 0.2], [0.5, 0.5, 0.4])
    assert (s["wins"], s["ties"], s["losses"], s["n"]) == (1, 1, 1, 3)
    assert s["mean_diff"] == pytest.approx(0.1)
    assert s["ci_low"] <= s["mean_diff"] <= s["ci_high"]
    assert s == paired_summary([1.0, 0.5, 0.2], [0.5, 0.5, 0.4])   # seeded


def test_paired_summary_constant_difference_has_zero_width():
    s = paired_summary([0.75, 0.75], [0.25, 0.25])
    assert (s["ci_low"], s["ci_high"]) == (0.5, 0.5)


def test_sign_test_hand_computed():
    assert sign_test_p(4, 0) == 0.125            # 2 * 1/16
    assert sign_test_p(10, 1) == 24 / 2048       # 2 * (1 + 11) / 2^11
    assert sign_test_p(3, 2) == 1.0              # capped at 1
    assert sign_test_p(0, 0) == 1.0


def test_adjudication_counts():
    def row(cid, llm, human, final):
        return {"question_id": "q01", "chunk_id": cid, "llm_label": llm,
                "human_label": human, "final_label": final}

    rows = [row("a", "1", "0", "1"),   # relevance, toward LLM
            row("b", "0", "1", "1"),   # relevance, toward blind
            row("c", "2", "1", "2"),   # 2-vs-1, changed to 2
            row("d", "2", "1", "1"),   # 2-vs-1, kept
            row("e", "1", "1", "1"),   # agreement
            row("f", "0", "", "0")]    # outside the sample
    c = adjudication_counts(rows, [("q01", x) for x in "abcde"])
    assert (c["graded_disagreements"], c["binary_disagreements"]) == (4, 2)
    assert (c["binary_resolved_toward_llm"], c["binary_resolved_toward_blind"]) == (1, 1)
    assert (c["llm2_human1_pairs"], c["llm2_human1_changed_to_2"],
            c["llm2_human1_kept_1"]) == (2, 1, 1)
    assert c["pool_final_relevance_differs_from_llm"] == 1
