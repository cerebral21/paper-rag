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

ABSTAIN_TEXT = ("I don't have enough information in the provided documents "
                "to answer this question. No relevant passages were found.")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prompt_source(source):
    """A passage's source path as written in the prompt (and so in the cache key)."""
    path = str(source).replace("\\", "/")
    if os.path.isabs(path):
        path = os.path.relpath(path, ROOT).replace("\\", "/")
    return posixpath.normpath(path)


def build_prompt(query: str, retrieved_docs) -> str:
    """The exact prompt sent to the LLM for these passages."""
    context_parts = []
    for i, (doc, score) in enumerate(retrieved_docs):
        source = prompt_source(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Passage {i+1}] (Source: {source}, Page: {page})\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(context_parts)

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


@dataclass
class Generation:
    answer: str
    abstained: bool        # True: no passage passed the cutoff, so no LLM call
    llm_called: bool       # True: a real (paid) OpenAI request was sent
    cached: bool           # True: answer served from the disk cache
    cost_usd: float        # actual cost of this request (0.0 if cached or abstained)


def generate(query: str, retrieved_docs, llm: GuardedLLM, source="unknown") -> Generation:
    """Answer from retrieved passages, or abstain without an LLM call if there are none.

    Raises src.llm.SpendCapExceeded / MissingAPIKey before sending anything
    when a paid call is not allowed.
    """
    if not retrieved_docs:
        return Generation(ABSTAIN_TEXT, True, False, False, 0.0)
    res = llm.complete(build_prompt(query, retrieved_docs), source=source)
    return Generation(res.text, False, not res.cached, res.cached, res.cost_usd)
