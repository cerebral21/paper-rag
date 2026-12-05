"""Statistics for the LLM labels. No LLM calls.

    python scripts/label_stats.py

- label distribution (pass 1, all pool pairs) per question type
- LLM-vs-LLM agreement on the 50-pair relabel (pass 2 vs pass 1): raw
  agreement, binary Cohen's kappa (relevant = label >= 1, and strict = 2),
  quadratic-weighted kappa on 0/1/2, and the confusion matrix
- checks that pass 2 is exactly the seeded sample of eval/pool.jsonl
"""
import csv
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics import (binary_kappa, confusion_matrix, raw_agreement,  # noqa: E402
                         weighted_kappa)

PASS2_SEED = 20261206
PASS2_N = 50
TYPES = ("answerable", "partial", "not_answerable")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def main():
    os.chdir(ROOT)
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        qtype = {r["question_id"]: r["type"] for r in csv.DictReader(f)}
    with open("eval/labels.csv", encoding="utf-8", newline="") as f:
        labels = {(r["question_id"], r["chunk_id"]): int(r["llm_label"]) for r in csv.DictReader(f)}
    pool = load_jsonl("eval/pool.jsonl")
    if set(labels) != {(p["question_id"], p["chunk_id"]) for p in pool}:
        sys.exit("ERROR: eval/labels.csv does not cover exactly the pool")

    print(f"LLM label distribution, pass 1 (n = {len(labels)} pool pairs)")
    print(f"{'type':<16}{'pairs':>6}{'0':>7}{'1':>7}{'2':>7}{'>=1':>8}{'%>=1':>7}")
    for t in TYPES + ("all",):
        vals = [v for (q, _), v in labels.items() if t == "all" or qtype[q] == t]
        c = Counter(vals)
        rel = c[1] + c[2]
        print(f"{t:<16}{len(vals):>6}{c[0]:>7}{c[1]:>7}{c[2]:>7}{rel:>8}{100 * rel / len(vals):>6.1f}%")
    qs_no_rel = sorted(q for q in qtype
                       if not any(v >= 1 for (qq, _), v in labels.items() if qq == q))
    print("questions with no pair labelled >= 1:",
          ", ".join(f"{q} ({qtype[q]})" for q in qs_no_rel) or "none")

    sample = random.Random(PASS2_SEED).sample(pool, PASS2_N)
    p2 = load_jsonl("eval/llm_labels/pass2.jsonl")
    if [(s["question_id"], s["chunk_id"]) for s in sample] != \
            [(r["question_id"], r["chunk_id"]) for r in p2]:
        sys.exit("ERROR: pass2.jsonl is not the seeded sample of eval/pool.jsonl")
    a = [labels[(r["question_id"], r["chunk_id"])] for r in p2]
    b = [r["llm_label"] for r in p2]
    print(f"\nLLM-vs-LLM agreement on {len(p2)} pairs (seed {PASS2_SEED}; "
          f"pass 1 = rows, pass 2 = columns)")
    print(f"  sample types: {dict(Counter(qtype[r['question_id']] for r in p2))}")
    print(f"  raw agreement (0/1/2):          {raw_agreement(a, b):.3f}")
    bk1, bk2 = binary_kappa(a, b, 1), binary_kappa(a, b, 2)
    print(f"  binary kappa, lenient (>=1):    {bk1:.3f}" if bk1 is not None else "  binary kappa lenient: undefined")
    print(f"  binary kappa, strict (=2):      {bk2:.3f}" if bk2 is not None else "  binary kappa strict: undefined")
    print(f"  binary raw agreement (>=1):     {raw_agreement([x >= 1 for x in a], [y >= 1 for y in b]):.3f}")
    print(f"  quadratic-weighted kappa:       {weighted_kappa(a, b):.3f}")
    m = confusion_matrix(a, b)
    print("  confusion matrix:      p2=0  p2=1  p2=2")
    for i, row in enumerate(m):
        print(f"                  p1={i} " + "".join(f"{v:>6}" for v in row))


if __name__ == "__main__":
    main()
