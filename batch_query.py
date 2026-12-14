"""Answer every question in questions.txt and write results/ (one file per question).

    python batch_query.py                          # dry run: retrieval + cost estimate, no spend
    python batch_query.py --confirm --cap 0.05     # spend at most $0.05 on uncached answers

Retrieval runs first for all questions (free). Each question then falls into one
of three groups: no passage passed the cutoff (abstain, no LLM call), answer
already in the disk cache (free), or a paid call. The estimate for the paid group
is an upper bound (exact prompt tokens + LLM_MAX_TOKENS output each, at the
prices in config.py). Without --confirm nothing is sent. With --confirm the run
refuses to start if the estimate exceeds --cap, and stops before any call that
would take this run's actual spend past --cap.
"""
import argparse
import os
import re
import sys

import src.quiet  # noqa: F401  (must come before HF/LangChain imports)
from dotenv import load_dotenv

import config
from src.embeddings import load_vector_store
from src.generation import build_prompt, generate
from src.llm import GuardedLLM, SpendCapExceeded, estimate_usd, prompt_tokens
from src.retrieval import retrieve_hybrid

PRICES = (f"{config.LLM_MODEL}: ${config.LLM_PRICE_INPUT_PER_1M}/1M input, "
          f"${config.LLM_PRICE_OUTPUT_PER_1M}/1M output (config.py)")


def slugify(text, max_len=50):
    """Convert question text to a safe filename."""
    slug = re.sub(r'[^\w\s-]', '', text.lower().strip())
    slug = re.sub(r'[\s]+', '_', slug)
    return slug[:max_len]


def format_result(query, results, answer):
    """Same layout as the console output (and results_25_final/)."""
    lines = [f"Query: {query}", f"Retrieved {len(results)} passages\n"]
    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        lines.append(f"--- Passage {i+1} (score: {score:.4f}) ---")
        lines.append(f"Source: {source}, Page: {page}")
        lines.append(doc.page_content[:300] + "...\n")
    lines.append("=" * 60)
    lines.append(f"ANSWER:\n{answer}")
    return "\n".join(lines)


def read_questions(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true", help="allow paid OpenAI calls")
    ap.add_argument("--cap", type=float, help="max USD this run may spend (required with --confirm)")
    ap.add_argument("--questions", default=config.QUESTIONS_FILE)
    ap.add_argument("--out", default=config.RESULTS_DIR)
    args = ap.parse_args(argv)
    if args.confirm and args.cap is None:
        ap.error("--confirm requires --cap")

    load_dotenv()
    if not os.path.exists(args.questions):
        sys.exit(f"ERROR: '{args.questions}' not found (one question per line).")
    questions = read_questions(args.questions)
    if not questions:
        sys.exit(f"No questions found in {args.questions}")
    print(f"Found {len(questions)} questions. Retrieving (no LLM calls)...")

    vector_store = load_vector_store()
    llm = GuardedLLM(args.cap if args.cap is not None else 0.0, scope="session")
    plan = []   # (question, results, prompt or None, status)
    for q in questions:
        results = retrieve_hybrid(vector_store, q)
        if not results:
            plan.append((q, results, None, "abstain"))
            continue
        prompt = build_prompt(q, results)
        plan.append((q, results, prompt, "cached" if llm.cached(prompt) else "paid"))

    paid = [p for p in plan if p[3] == "paid"]
    est = sum(estimate_usd(p[2]) for p in paid)
    in_tok = sum(prompt_tokens(p[2]) for p in paid)
    counts = {s: sum(1 for p in plan if p[3] == s) for s in ("abstain", "cached", "paid")}
    print(f"\nAbstain (no LLM call): {counts['abstain']}   cached (free): {counts['cached']}   "
          f"paid calls: {counts['paid']}")
    print(f"Estimated cost, upper bound: ${est:.4f}  "
          f"({in_tok} input tokens + {len(paid)} x {config.LLM_MAX_TOKENS} max output tokens)")
    print(f"Prices: {PRICES}")

    if paid and not args.confirm:
        print("\nDry run: nothing sent and no results written. "
              "Re-run with --confirm --cap <USD> to generate answers.")
        return 0
    if paid and est > args.cap:
        print(f"\nREFUSED: estimate ${est:.4f} exceeds --cap ${args.cap:.4f}. Nothing sent.")
        return 2

    os.makedirs(args.out, exist_ok=True)
    paths = []
    for i, (q, results, _prompt, _status) in enumerate(plan, 1):
        try:
            gen = generate(q, results, llm, source="batch_query")
        except SpendCapExceeded as e:
            print(f"\nSTOPPED at question {i}: {e}")
            break
        path = os.path.join(args.out, f"{i:02d}_{slugify(q)}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(format_result(q, results, gen.answer))
        paths.append(path)
        tag = "abstain" if gen.abstained else ("cached" if gen.cached else f"${gen.cost_usd:.5f}")
        print(f"[{i}/{len(plan)}] {tag:>9}  {path}")

    combined_path = os.path.join(args.out, "all_results.txt")
    with open(combined_path, "w", encoding="utf-8") as f:
        for path in paths:
            with open(path, "r", encoding="utf-8") as qf:
                f.write(qf.read())
            f.write("\n\n" + "#" * 80 + "\n\n")
    print(f"\nActual spend this run: ${llm.spent():.5f}  (ledger: {llm.ledger_path})")
    print(f"Saved {len(paths)} results and {combined_path}")
    return 0 if len(paths) == len(plan) else 1


if __name__ == "__main__":
    sys.exit(main())
