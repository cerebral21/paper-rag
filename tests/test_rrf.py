import pytest
from langchain_core.documents import Document

from src.chunking import make_chunk_id
from src.retrieval import reciprocal_rank_fusion


def d(text, source="a.pdf", page=0):
    return Document(page_content=text,
                    metadata={"source": source, "page": page,
                              "chunk_id": make_chunk_id(source, page, text)})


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


def test_same_text_on_different_pages_stays_separate():
    # KNOWN_ISSUES #1: running headers repeat the same text on many pages.
    p3, p7 = d("Header text", page=3), d("Header text", page=7)
    fused = reciprocal_rank_fusion([[(p3, 1.0)], [(p7, 1.0)]], k_rrf=60)
    assert [doc.metadata["page"] for doc, _ in fused] == [3, 7]
    assert [s for _, s in fused] == pytest.approx([1 / 61, 1 / 61])


def test_same_long_prefix_different_text_stays_separate():
    a, b = d("x" * 200 + " first"), d("x" * 200 + " second")
    assert len(reciprocal_rank_fusion([[(a, 1.0)], [(b, 1.0)]])) == 2


def test_same_chunk_from_both_searches_is_one_entry():
    # Two separate objects for one chunk, as the dense and BM25 lists give.
    fused = reciprocal_rank_fusion([[(d("A"), 0.1)], [(d("A"), 9.0)]], k_rrf=60)
    assert len(fused) == 1
    assert fused[0][1] == pytest.approx(2 / 61)
