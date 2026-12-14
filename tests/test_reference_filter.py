import os

import pytest
from langchain_core.documents import Document

from src.chunking import filter_reference_chunks, is_reference_chunk

PROSE = ("We train a cross-encoder on query-passage pairs and compare it with a "
         "bi-encoder baseline. Results improve on all benchmarks, in line with "
         "earlier findings (Smith et al., 2020).")


@pytest.mark.parametrize("text", [
    "Some closing remarks.\n\nReferences\n\nA. Author. A paper title. 2021.",
    "7 Bibliography\nfoo",
    "See https://a.org/x and https://b.org/y and https://c.org/z for details.",
    "[1] Smith, J. Paper one. [2] Doe, A. Paper two. [3] Roe, B. Paper three.",
    "arXiv preprint arXiv:2101.00001. doi: 10.1/abc. arXiv:2202.00002.",
    "In Proceedings of the ACL. Association for Computational Linguistics, 2020.",
    "Code at github.com/a, github.com/b and huggingface.co/c.",
])
def test_reference_like_chunks_are_removed(text):
    assert is_reference_chunk(text)


@pytest.mark.parametrize("text", [
    PROSE,
    "LambdaMART combines gradient-boosted trees with the LambdaRank gradient.",
    "Table 3 shows nDCG@10 of 0.512 for the hybrid model and 0.478 for BM25.",
    "The references in the prompt are resolved by the agent's memory module.",
])
def test_content_chunks_are_kept(text):
    assert not is_reference_chunk(text)


def test_filter_reference_chunks_keeps_order_and_metadata():
    docs = [Document(page_content=PROSE, metadata={"page": 1}),
            Document(page_content="References\n[1] x", metadata={"page": 2}),
            Document(page_content="Second content chunk.", metadata={"page": 3})]
    kept = filter_reference_chunks(docs)
    assert [d.metadata["page"] for d in kept] == [1, 3]


DOCS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "documents")


@pytest.mark.skipif(not os.path.isdir(DOCS), reason="corpus not present")
def test_filter_counts_on_committed_corpus():
    # Same numbers as `python scripts/filter_stats.py` and the README, with the
    # pinned PyMuPDF. A failure on another platform means its text extraction
    # differs from the reference (Windows) environment: report it, don't relax it.
    import config
    from src.chunking import chunk_fixed_size, load_documents
    chunks = chunk_fixed_size(load_documents(DOCS), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    removed = sum(is_reference_chunk(c.page_content) for c in chunks)
    assert (len(chunks), removed, len(chunks) - removed) == (1605, 186, 1419)
