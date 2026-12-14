"""
Interactive single-query mode. For batch evaluation, use batch_query.py instead.

    python main.py                          # retrieval + cost estimate; cached answers only
    python main.py --confirm --cap 0.01     # allow paid answers, at most $0.01 this session
"""
import argparse

import src.quiet  # noqa: F401  (must come before HF/LangChain imports)
from dotenv import load_dotenv

from src.embeddings import load_vector_store
from src.generation import build_prompt, generate
from src.llm import GuardedLLM, MissingAPIKey, SpendCapExceeded, estimate_usd
from src.retrieval import retrieve_hybrid


def query(question: str, vector_store, llm: GuardedLLM, confirm: bool):
    """Run a single query through the full hybrid retrieval + generation pipeline."""
    results = retrieve_hybrid(vector_store, question)

    print(f"\nQuery: {question}")
    print(f"Retrieved {len(results)} passages\n")

    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        print(f"--- Passage {i+1} (score: {score:.4f}) ---")
        print(f"Source: {source}, Page: {page}")
        print(doc.page_content[:300] + "...\n")

    if results and not llm.cached(build_prompt(question, results)):
        est = estimate_usd(build_prompt(question, results))
        print(f"Estimated cost of this answer (upper bound): ${est:.5f}; "
              f"remaining this session: ${llm.remaining():.5f}")
        if not confirm:
            print("Not sent: start with --confirm --cap <USD> to allow paid answers.")
            return
    try:
        gen = generate(question, results, llm, source="main")
    except (SpendCapExceeded, MissingAPIKey) as e:
        print(f"Not sent: {e}")
        return
    print(f"{'='*60}")
    print(f"ANSWER:\n{gen.answer}")
    if gen.llm_called:
        print(f"(cost ${gen.cost_usd:.5f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="allow paid OpenAI calls")
    ap.add_argument("--cap", type=float, default=0.0, help="max USD for this session")
    args = ap.parse_args()
    if args.confirm and args.cap <= 0:
        ap.error("--confirm requires --cap > 0")
    load_dotenv()

    print("Loading vector store...")
    vector_store = load_vector_store()
    llm = GuardedLLM(args.cap, scope="session")
    print("Ready.\n")

    while True:
        q = input("Enter your question (or 'quit' to exit): ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        query(q, vector_store, llm, args.confirm)
