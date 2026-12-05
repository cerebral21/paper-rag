"""Draw the stratified human-validation sample. No LLM calls.

    python scripts/draw_sample.py            # writes eval/human_sample.csv

Design (agreed at Checkpoint 2):
- 100 pairs from eval/labels.csv (the 719-pair pool), strata = question type x llm_label.
- All not-answerable pairs with llm_label >= 1 are included (census stratum).
- The remaining pairs: 55 with llm_label = 0 and (45 - census) with llm_label >= 1,
  each group allocated across its strata in proportion to stratum pool size
  (largest-remainder rounding, ties broken by stratum name). Within a stratum,
  pairs are drawn uniformly at random.
- q22 pairs with llm_label >= 1 would be forced in if there were <= 6 of them;
  the script checks this and reports which rule applied.
- The output rows are in review order (shuffled), so the review tool shows them
  in file order.

Output columns: review_order, question_id, chunk_id, stratum, stratum_pool_size,
stratum_sample_size, selection (census | random).
The stratum reveals the LLM label: the reviewer must not open this file before
finishing the blind pass.
"""
import csv
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLE_SEED = 20261207
N_TOTAL = 100
N_NEG = 55
Q22_FORCE_MAX = 6
TYPES = ("answerable", "partial", "not_answerable")


def largest_remainder(total, sizes):
    """Split `total` over {name: size} proportionally; ties broken by name."""
    pool = sum(sizes.values())
    quotas = {k: total * v / pool for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    left = total - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[:left]:
        alloc[k] += 1
    return alloc


def main():
    os.chdir(ROOT)
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        qtype = {r["question_id"]: r["type"] for r in csv.DictReader(f)}
    with open("eval/labels.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    strata = defaultdict(list)
    for r in rows:
        strata[f"{qtype[r['question_id']]}|{r['llm_label']}"].append(
            (r["question_id"], r["chunk_id"]))
    for k in strata:
        strata[k].sort()

    census = [k for k in strata if k.startswith("not_answerable|") and not k.endswith("|0")]
    n_census = sum(len(strata[k]) for k in census)

    q22_pos = [p for k, v in strata.items() if not k.endswith("|0") for p in v if p[0] == "q22"]
    force_q22 = len(q22_pos) <= Q22_FORCE_MAX
    print(f"q22 pairs with llm_label >= 1: {len(q22_pos)} -> "
          f"{'forced in' if force_q22 else f'not forced (> {Q22_FORCE_MAX}); drawn at random'}")
    if force_q22:
        sys.exit("ERROR: q22 forcing is not implemented for this pool; "
                 "the design must be revisited before drawing")

    neg = {k: len(v) for k, v in strata.items() if k.endswith("|0")}
    pos = {k: len(v) for k, v in strata.items() if not k.endswith("|0") and k not in census}
    alloc = {**largest_remainder(N_NEG, neg),
             **largest_remainder(N_TOTAL - N_NEG - n_census, pos),
             **{k: len(strata[k]) for k in census}}

    rng = random.Random(SAMPLE_SEED)
    picked = []
    for k in sorted(alloc):
        sel = "census" if k in census else "random"
        chosen = strata[k] if sel == "census" else rng.sample(strata[k], alloc[k])
        picked += [(q, c, k, len(strata[k]), alloc[k], sel) for q, c in chosen]
    if len(picked) != N_TOTAL:
        sys.exit(f"ERROR: drew {len(picked)} pairs, expected {N_TOTAL}")
    rng.shuffle(picked)

    with open("eval/human_sample.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["review_order", "question_id", "chunk_id", "stratum", "stratum_pool_size",
                    "stratum_sample_size", "selection"])
        for i, p in enumerate(picked, 1):
            w.writerow([i, *p])

    print(f"seed {SAMPLE_SEED}: {N_TOTAL} pairs -> eval/human_sample.csv\n")
    print(f"{'stratum (type|llm_label)':<26}{'pool':>6}{'sample':>8}{'rate':>8}  selection")
    for k in sorted(alloc, key=lambda k: (TYPES.index(k.split('|')[0]), k)):
        sel = "census" if k in census else "random"
        print(f"{k:<26}{len(strata[k]):>6}{alloc[k]:>8}{alloc[k] / len(strata[k]):>8.1%}  {sel}")
    n_pos = sum(v for k, v in alloc.items() if not k.endswith("|0"))
    print(f"{'total':<26}{len(rows):>6}{N_TOTAL:>8}   (llm_label >= 1: {n_pos}, = 0: {N_TOTAL - n_pos})")
    by_type = defaultdict(int)
    for k, v in alloc.items():
        by_type[k.split("|")[0]] += v
    print("by type: " + ", ".join(f"{t}={by_type[t]}" for t in TYPES))
    print(f"distinct questions in sample: {len({p[0] for p in picked})} of 25")


if __name__ == "__main__":
    main()
