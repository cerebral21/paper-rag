"""Grounded answer generation over retrieved passages.

The prompt wording is unchanged from the version that produced
results_25_final/. Source paths in it are now written repo-relative with forward
slashes on every platform; those answers were generated with Windows-style paths
(eval/KNOWN_ISSUES.md).
Generation never reads .env: the OpenAI key comes from the environment
(CLI scripts call load_dotenv themselves; the API does not).
"""
import os
import posixpath
from dataclasses import dataclass

from src.llm import GuardedLLM
from src.metrics import is_abstention

ABSTAIN_TEXT = ("I don't have enough information in the provided documents "
                "to answer this question. No relevant passages were found.")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prompt_source(source):
    """A passage's source path as written in the prompt (and so in the cache key)."""
    path = str(source).replace("\\", "/")
    if os.path.isabs(path):
        path = os.path.relpath(path, ROOT).replace("\\", "/")
    return posixpath.normpath(path)


def build_context(retrieved_docs) -> str:
    """The passages as they appear in every prompt, numbered from 1."""
    context_parts = []
    for i, (doc, score) in enumerate(retrieved_docs):
        source = prompt_source(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Passage {i+1}] (Source: {source}, Page: {page})\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(context_parts)


def build_prompt(query: str, retrieved_docs) -> str:
    """The exact prompt sent to the LLM for these passages."""
    context = build_context(retrieved_docs)
    prompt = f"""You are a technical documentation assistant. Answer the user's
question based on the provided context passages below.

Rules:
- Base your answer on the information found in the provided passages
- Cite which passage number supports each claim, e.g. [Passage 1]
- If the passages contain relevant information, synthesize it into a clear answer
- If only part of the question can be answered from the passages, answer that
  part thoroughly and explicitly state which aspects the documents don't cover.
  For example: "Based on the documents, [answer the answerable part]. However,
  the provided documents do not discuss [unanswered aspect]."
- If the passages truly contain no relevant information at all, say:
  "I don't have enough information in the provided documents to answer
  this question."
- Do not add information that isn't supported by the passages, even if you
  know the answer from general knowledge
- If passages mention a concept briefly without explaining it, say what the
  documents state and note that they don't provide a detailed explanation

Context:
{context}

Question: {query}

Answer:"""
    return prompt


# Phase 5 prompts, as registered in eval/grounding/README.md (a test compares them).
STRICT_PROMPT = """You are a technical documentation assistant. Answer the user's question using
only the context passages below.

Rules:
- Every sentence ends with the citation of the passage or passages that support
  it, e.g. [Passage 1] or [Passage 1][Passage 3]. Do not write a sentence that
  no passage supports.
- State only what the passages say. Do not add background, definitions,
  explanations, comparisons or judgements of your own, even if you know them to
  be true.
- Check what the question takes for granted. If it assumes something that the
  passages do not show, or that they contradict, say so first, and say what the
  passages do show.
- If the passages answer only part of the question, answer that part and then
  state what is missing: which parts of the question the passages do not cover.
  A sentence about what is missing needs no citation.
- If the passages contain nothing that answers any part of the question, reply
  with exactly: "I don't have enough information in the provided documents to
  answer this question."

Context:
{context}

Question: {query}

Answer:"""

VERIFY_PROMPT = """You are checking an answer against the passages it was written from.

Take the answer one sentence at a time and compare each sentence with the
passage or passages it cites:
- If the cited passages state or directly imply all of it, keep it as it is.
- If they support only part of it, rewrite it so that it says only that part.
- If they do not support it but another passage does, change the citation.
- Otherwise remove it.
Do not add information. Keep the [Passage N] citations. Keep sentences that only
say what the passages do not cover, or that the question assumes something the
passages do not show, unless a passage shows they are wrong. Reply with the
revised answer only, with no commentary. If no sentence about the subject is
left, reply with exactly: "I don't have enough information in the provided
documents to answer this question."

Context:
{context}

Question: {query}

Answer to check:
{answer}

Revised answer:"""


def build_strict_prompt(query: str, retrieved_docs) -> str:
    return STRICT_PROMPT.format(context=build_context(retrieved_docs), query=query)


def build_verify_prompt(query: str, retrieved_docs, answer: str) -> str:
    return VERIFY_PROMPT.format(context=build_context(retrieved_docs), query=query,
                                answer=answer)


@dataclass
class Generation:
    answer: str
    abstained: bool        # True: no passage passed the cutoff, so no LLM call
    llm_called: bool       # True: a real (paid) OpenAI request was sent
    cached: bool           # True: answer served from the disk cache
    cost_usd: float        # actual cost of this request (0.0 if cached or abstained)


PROMPT_VARIANTS = ("v0", "v1", "v2")


def generate(query: str, retrieved_docs, llm: GuardedLLM, source="unknown",
             prompt_variant="v0") -> Generation:
    """Answer from retrieved passages, or abstain without an LLM call if there are none.

    Raises src.llm.SpendCapExceeded / MissingAPIKey before sending anything
    when a paid call is not allowed.

    prompt_variant: "v0" (default, the current prompt), "v1" (strict citations)
    or "v2" (v1, then a second call that checks the answer against the passages).
    v1 and v2 are kept for further work: no improvement over v0 has been shown
    (eval/grounding/).
    """
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt_variant must be one of {PROMPT_VARIANTS}")
    if not retrieved_docs:
        return Generation(ABSTAIN_TEXT, True, False, False, 0.0)
    build = build_prompt if prompt_variant == "v0" else build_strict_prompt
    calls = [llm.complete(build(query, retrieved_docs), source=source)]
    if prompt_variant == "v2" and not is_abstention(calls[0].text):
        verify = build_verify_prompt(query, retrieved_docs, calls[0].text.strip())
        calls.append(llm.complete(verify, source=source))
    return Generation(calls[-1].text, False, any(not c.cached for c in calls),
                      all(c.cached for c in calls), sum(c.cost_usd for c in calls))
