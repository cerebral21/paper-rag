import hashlib

import pytest
from langchain_core.documents import Document

from src.chunking import assign_chunk_ids, make_chunk_id


def test_known_value():
    # Golden value: if this changes, every label in eval/labels.csv is orphaned.
    expected = hashlib.sha1("paper.pdf|3|some text".encode("utf-8")).hexdigest()[:16]
    assert make_chunk_id("data/documents/paper.pdf", 3, "some text") == expected


def test_deterministic():
    assert make_chunk_id("a.pdf", 1, "x") == make_chunk_id("a.pdf", 1, "x")


def test_independent_of_path_separator_and_directory():
    win = make_chunk_id("data/documents\paper.pdf", 0, "t")
    nix = make_chunk_id("data/documents/paper.pdf", 0, "t")
    other_dir = make_chunk_id("/elsewhere/paper.pdf", 0, "t")
    assert win == nix == other_dir


@pytest.mark.parametrize("args", [("b.pdf", 1, "x"), ("a.pdf", 2, "x"), ("a.pdf", 1, "y")])
def test_changes_with_source_page_or_text(args):
    assert make_chunk_id(*args) != make_chunk_id("a.pdf", 1, "x")


def test_page_int_and_str_agree():
    assert make_chunk_id("a.pdf", 1, "x") == make_chunk_id("a.pdf", "1", "x")


def test_assign_is_position_independent():
    docs = [Document(page_content=t, metadata={"source": "a.pdf", "page": 0}) for t in "abc"]
    ids = {d.page_content: d.metadata["chunk_id"] for d in assign_chunk_ids(docs)}
    rev = [Document(page_content=t, metadata={"source": "a.pdf", "page": 0}) for t in "cba"]
    ids_rev = {d.page_content: d.metadata["chunk_id"] for d in assign_chunk_ids(rev)}
    assert ids == ids_rev


def test_assign_rejects_duplicates():
    dup = [Document(page_content="same", metadata={"source": "a.pdf", "page": 0}) for _ in range(2)]
    with pytest.raises(ValueError, match="collision"):
        assign_chunk_ids(dup)
