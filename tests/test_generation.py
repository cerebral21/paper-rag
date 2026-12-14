"""Abstention path and generation wiring. The LLM is mocked; no network."""
import os
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.generation import (ABSTAIN_TEXT, ROOT, build_prompt, build_strict_prompt,
                            build_verify_prompt, generate)
from src.llm import GuardedLLM, cache_key


class ExplodingClient:
    def invoke(self, prompt):
        raise AssertionError("the LLM must not be called")


class FakeClient:
    def __init__(self, answer="It is X [Passage 1]."):
        self.answer = answer
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.answer,
                               usage_metadata={"input_tokens": 500, "output_tokens": 20})


def guard(tmp_path, client, cap=1.0):
    return GuardedLLM(cap, cache_dir=str(tmp_path), client_factory=lambda: client)


def doc(text, page=0):
    return Document(page_content=text,
                    metadata={"source": "data/documents/a.pdf", "page": page, "chunk_id": "c1"})


def test_no_passages_abstains_without_llm_call(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)   # would fail if a call were attempted
    gen = generate("Anything?", [], guard(tmp_path, ExplodingClient(), cap=0.0))
    assert gen.abstained and not gen.llm_called and not gen.cached
    assert gen.answer == ABSTAIN_TEXT
    assert gen.cost_usd == 0.0


def test_passages_call_llm_once_then_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = FakeClient()
    g = guard(tmp_path, client)
    docs = [(doc("X is defined as..."), 1.2)]
    first = generate("What is X?", docs, g)
    second = generate("What is X?", docs, g)
    assert len(client.prompts) == 1
    assert client.prompts[0] == build_prompt("What is X?", docs)
    assert first.llm_called and not first.cached and first.cost_usd > 0
    assert second.cached and not second.llm_called and second.cost_usd == 0.0
    assert second.answer == first.answer


def test_prompt_cites_numbered_passages_with_source_and_page():
    p = build_prompt("Q?", [(doc("alpha", page=3), 1.0), (doc("beta", page=7), 0.5)])
    assert "[Passage 1] (Source: data/documents/a.pdf, Page: 3)\nalpha" in p
    assert "[Passage 2] (Source: data/documents/a.pdf, Page: 7)\nbeta" in p
    assert p.rstrip().endswith("Question: Q?\n\nAnswer:")


@pytest.mark.parametrize("n", [1, 10])
def test_prompt_has_one_block_per_passage(n):
    p = build_prompt("Q?", [(doc(f"t{i}"), 0.0) for i in range(n)])
    assert p.count("[Passage ") == n + 1   # +1: the citation example in the rules


@pytest.mark.parametrize("source", [
    "data/documents\\a.pdf",                      # how Windows ingest stores it
    "data\\documents\\a.pdf",
    "./data/documents/a.pdf",
    os.path.join(ROOT, "data", "documents", "a.pdf"),
])
def test_prompt_and_cache_key_do_not_depend_on_path_style(source):
    other = Document(page_content="alpha", metadata={"source": source, "page": 0})
    expected = build_prompt("Q?", [(doc("alpha"), 1.0)])
    assert build_prompt("Q?", [(other, 1.0)]) == expected
    assert cache_key(build_prompt("Q?", [(other, 1.0)])) == cache_key(expected)
    assert "(Source: data/documents/a.pdf, Page: 0)" in expected


@pytest.mark.parametrize("variant, n_calls", [("v0", 1), ("v1", 1), ("v2", 2)])
def test_prompt_variant_selects_the_calls(tmp_path, monkeypatch, variant, n_calls):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = FakeClient()
    docs = [(doc("alpha"), 1.0)]
    gen = generate("Q?", docs, guard(tmp_path, client), prompt_variant=variant)
    first = build_prompt("Q?", docs) if variant == "v0" else build_strict_prompt("Q?", docs)
    assert len(client.prompts) == n_calls and client.prompts[0] == first
    if variant == "v2":
        assert client.prompts[1] == build_verify_prompt("Q?", docs, "It is X [Passage 1].")
    assert gen.llm_called and not gen.cached and gen.cost_usd > 0


def test_v2_does_not_verify_an_abstention(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = FakeClient(ABSTAIN_TEXT)
    gen = generate("Q?", [(doc("alpha"), 1.0)], guard(tmp_path, client), prompt_variant="v2")
    assert len(client.prompts) == 1 and gen.answer == ABSTAIN_TEXT


def test_unknown_prompt_variant_is_refused(tmp_path):
    with pytest.raises(ValueError):
        generate("Q?", [], guard(tmp_path, ExplodingClient()), prompt_variant="v3")
