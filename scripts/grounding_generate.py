"""Generate the Phase 5 answers: V0 (current prompt), V1 (strict), V2 (V1 + verification).

    python scripts/grounding_generate.py                        # estimate only, no spend
    python scripts/grounding_generate.py --confirm --cap 0.30   # spend

Passages are the `final` set of eval/runs/full.jsonl; no retrieval is run. Every
call goes through src/llm.py with its own cache and ledger, so a rerun costs
nothing and the cap covers everything this phase has ever spent. Writes
results_phase5/<variant>/ (the layout of results_25_final/) and
results_phase5/costs.csv. Definitions: eval/grounding/README.md.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.quiet  # noqa: E402,F401  (must come before HF/LangChain imports)
from dotenv import load_dotenv  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

import config  # noqa: E402
from batch_query import format_result, slugify  # noqa: E402
from src.answers import read_answers, read_jsonl, read_passages  # noqa: E402
from src.generation import (ABSTAIN_TEXT, build_prompt, build_strict_prompt,  # noqa: E402
                            build_verify_prompt)
from src.llm import GuardedLLM, cost_usd, estimate_usd, prompt_tokens  # noqa: E402
from src.metrics import is_abstention  # noqa: E402

PHASE_CAP_USD = 0.30          # approved by the owner for the whole phase
CACHE_DIR = os.path.join(config.LLM_CACHE_DIR, "phase5")
OUT_DIR = "results_phase5"
VARIANTS = ("v0", "v1", "v2")
COST_FIELDS = ["variant", "question_id", "calls", "input_tokens", "output_tokens", "cost_usd"]


def load_items():
    """[(question_id, question, [(Document, score), ...])] in question order."""
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        questions = {r["question_id"]: r["question"] for r in csv.DictReader(f)}
    passages = read_passages(read_answers())
    scores = {ln["question_id"]: [e["score"] for e in ln["final"]]
              for ln in read_jsonl("eval/runs/full.jsonl")}
    items = []
    for qid in sorted(passages):
        docs = [(Document(page_content=p["text"],
                          metadata={"source": f"data/documents/{p['source']}",
                                    "page": p["page"], "chunk_id": p["chunk_id"]}), s)
                for p, s in zip(passages[qid], scores[qid], strict=True)]
        items.append((qid, questions[qid], docs))
    return items


def upper_bound(llm, items):
    """Upper-bound cost of every call not yet in the cache."""
    total = 0.0
    for _, q, docs in items:
        if not docs:
            continue
        v0, v1 = build_prompt(q, docs), build_strict_prompt(q, docs)
        total += sum(estimate_usd(p) for p in (v0, v1) if llm.cached(p) is None)
        first = llm.cached(v1)
        if first is None:       # V1's answer is unknown: assume it is as long as it can be
            total += cost_usd(prompt_tokens(build_verify_prompt(q, docs, ""))
                              + config.LLM_MAX_TOKENS, config.LLM_MAX_TOKENS)
        elif not is_abstention(first["text"]):
            verify = build_verify_prompt(q, docs, first["text"].strip())
            if llm.cached(verify) is None:
                total += estimate_usd(verify)
    return total


def run_variants(llm, q, docs):
    """{variant: (answer, [LLMResult of each call it needed])}."""
    if not docs:
        return {v: (ABSTAIN_TEXT, []) for v in VARIANTS}
    r0 = llm.complete(build_prompt(q, docs), source="phase5:v0")
    r1 = llm.complete(build_strict_prompt(q, docs), source="phase5:v1")
    out = {"v0": (r0.text.strip(), [r0]), "v1": (r1.text.strip(), [r1])}
    if is_abstention(r1.text):
        out["v2"] = out["v1"]
    else:
        r2 = llm.complete(build_verify_prompt(q, docs, r1.text.strip()), source="phase5:v2")
        out["v2"] = (r2.text.strip(), [r1, r2])
    return out


def cost_row(variant, qid, results):
    """What the variant's calls for one question cost, cached or not."""
    in_tok = sum(r.input_tokens for r in results)
    out_tok = sum(r.output_tokens for r in results)
    return {"variant": variant, "question_id": qid, "calls": len(results),
            "input_tokens": in_tok, "output_tokens": out_tok,
            "cost_usd": f"{cost_usd(in_tok, out_tok):.8f}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true", help="allow paid OpenAI calls")
    ap.add_argument("--cap", type=float, help="max USD for the whole phase (with --confirm)")
    args = ap.parse_args()
    if args.confirm and args.cap is None:
        ap.error("--confirm requires --cap")
    if args.cap is not None and args.cap > PHASE_CAP_USD:
        ap.error(f"the approved cap for this phase is ${PHASE_CAP_USD:.2f}")
    os.chdir(ROOT)
    load_dotenv()
    try:    # use the operating system's certificate store (needed behind TLS inspection)
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

    llm = GuardedLLM(args.cap or 0.0, scope="ledger", cache_dir=CACHE_DIR)
    items = load_items()
    est, spent = upper_bound(llm, items), llm.ledger_total()
    print(f"{len(items)} questions, {sum(bool(d) for _, _, d in items)} with passages")
    print(f"{config.LLM_MODEL}: ${config.LLM_PRICE_INPUT_PER_1M}/1M input, "
          f"${config.LLM_PRICE_OUTPUT_PER_1M}/1M output (config.py)")
    print(f"Estimated cost of uncached calls, upper bound: ${est:.4f}; spent so far: ${spent:.4f}")
    if not args.confirm:
        print("Dry run: nothing sent. Re-run with --confirm --cap <USD>.")
        return 0
    if spent + est > args.cap:
        print(f"REFUSED: ${spent + est:.4f} would exceed --cap ${args.cap:.4f}. Nothing sent.")
        return 2

    files = {v: [] for v in VARIANTS}
    costs, truncated = [], []
    for i, (qid, q, docs) in enumerate(items, 1):
        for variant, (answer, results) in run_variants(llm, q, docs).items():
            folder = os.path.join(OUT_DIR, variant)
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{i:02d}_{slugify(q)}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(format_result(q, docs, answer))
            files[variant].append(path)
            costs.append(cost_row(variant, qid, results))
            if any(r.output_tokens >= config.LLM_MAX_TOKENS for r in results):
                truncated.append(f"{variant}/{qid}")
        print(f"[{i}/{len(items)}] {qid}")
    for variant, paths in files.items():
        with open(os.path.join(OUT_DIR, variant, "all_results.txt"), "w", encoding="utf-8") as out:
            for path in paths:
                with open(path, encoding="utf-8") as f:
                    out.write(f.read())
                out.write("\n\n" + "#" * 80 + "\n\n")
    with open(os.path.join(OUT_DIR, "costs.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COST_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(costs, key=lambda r: (r["variant"], r["question_id"])))
    print(f"Spent on this phase: ${llm.ledger_total():.5f} (ledger: {llm.ledger_path})")
    print(f"Answers cut off at {config.LLM_MAX_TOKENS} tokens: {truncated or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
