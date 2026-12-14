"""The Phase 5 prompts in the code are the ones registered in eval/grounding/README.md."""
import os
import re

from langchain_core.documents import Document

from src.generation import (ROOT, build_context, build_prompt, build_strict_prompt,
                            build_verify_prompt)

DOCS = [(Document(page_content="alpha {x}", metadata={"source": "data/documents/a.pdf",
                                                      "page": 3}), 1.0)]


def registered(name):
    with open(os.path.join(ROOT, "eval", "grounding", "README.md"), encoding="utf-8") as f:
        text = f.read()
    return re.search(rf"<!-- prompt:{name} -->\n```text\n(.*?)\n```", text, re.S).group(1)


def fill(template, **values):
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def test_strict_prompt_is_the_registered_one():
    expected = fill(registered("v1"), context=build_context(DOCS), query="Q?")
    assert build_strict_prompt("Q?", DOCS) == expected


def test_verify_prompt_is_the_registered_one():
    expected = fill(registered("v2"), context=build_context(DOCS), query="Q?",
                    answer="X [Passage 1].")
    assert build_verify_prompt("Q?", DOCS, "X [Passage 1].") == expected


def test_all_prompts_share_the_same_context():
    context = build_context(DOCS)
    for prompt in (build_prompt("Q?", DOCS), build_strict_prompt("Q?", DOCS),
                   build_verify_prompt("Q?", DOCS, "a")):
        assert context in prompt
