import pytest
from langchain_core.documents import Document

from src.retrieval import reciprocal_rank_fusion


def d(text, source="a.pdf", page=0):
    return Document(page_content=text, metadata={"source": source, "page": page})


def test_scores_and_order():
    A, B, C = d("A"), d("B"), d("C")
    fused = reciprocal_rank_fusion([[(A, 0.1), (B, 0.2)], [(B, 9.0), (C, 8.0)]], k_rrf=60)
    scores = {doc.page_content: s for doc, s in fused}
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["A"] == pytest.approx(1 / 61)
    assert scores["C"] == pytest.approx(1 / 62)
    assert [doc.page_content for doc, _ in fused] == ["B", "A", "C"]


def test_ignores_original_scores():
    A, B = d("A"), d("B")
    f1 = reciprocal_rank_fusion([[(A, 100.0), (B, -5.0)]])
    f2 = reciprocal_rank_fusion([[(A, -1.0), (B, 1e9)]])
    assert [x.page_content for x, _ in f1] == [x.page_content for x, _ in f2] == ["A", "B"]


def test_known_issue_same_text_different_page_is_merged():
    # Documents the current dedup key (eval/KNOWN_ISSUES.md): identical text from
    # the same source but different pages counts as one passage, and the first
    # one seen survives. Update this test when the key is fixed.
    p3, p7 = d("Header text", page=3), d("Header text", page=7)
    fused = reciprocal_rank_fusion([[(p3, 1.0)], [(p7, 1.0)]])
    assert len(fused) == 1
    assert fused[0][0].metadata["page"] == 3
    assert fused[0][1] == pytest.approx(2 / 61)
