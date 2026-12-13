"""Paired comparisons of three run pairs on answerable questions. No LLM calls.

    python scripts/compare.py

POST HOC: the pairs and metrics below were chosen after the metrics tables had
been seen. Only these comparisons are made:

    full            vs hybrid_rrf
    full__e5-large  vs full
    dense__e5-large vs dense

each on nDCG@5 (binary gains, label >= 1) and on returned-set precision where
both runs have it (only the `full` configuration returns a variable-size set).
The difference is first run minus second, per question. The 95% interval is a
percentile bootstrap of the mean difference: questions resampled with
replacement, 10,000 resamples, fixed seed. The sign-test p-value is the exact
two-sided binomial test on wins against losses, with ties dropped.

Writes eval/results/comparisons.md.
"""
import argparse
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from metrics import load_agreement, load_labels, load_questions, load_run  # noqa: E402

from src.metrics import binary_ndcg_at_k, returned_set_precision  # noqa: E402

PAIRS = (("full", "hybrid_rrf"), ("full__e5-large", "full"), ("dense__e5-large", "dense"))
METRICS = ("nDCG@5", "returned-set precision")
RESAMPLES = 10_000
SEED = 20261214
TIE = 1e-12


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="eval/runs")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--questions", default="eval/questions.csv")
    p.add_argument("--agreement", default="eval/results/agreement.json")
    p.add_argument("--out", default="eval/results/comparisons.md")
    return p.parse_args()


def percentile(sorted_values, q):
    """Linear-interpolation percentile, q in [0, 1]."""
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def sign_test_p(wins, losses):
    """Exact two-sided binomial test of wins vs losses at p = 0.5 (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired_summary(a, b, resamples=RESAMPLES, seed=SEED):
    """Wins/ties/losses of a over b, mean of a - b and its bootstrap 95% CI."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty lists")
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(resamples))
    wins, losses = sum(x > TIE for x in d), sum(x < -TIE for x in d)
    return {"n": n,
            "wins": wins,
            "ties": sum(abs(x) <= TIE for x in d),
            "losses": losses,
            "sign_p": sign_test_p(wins, losses),
            "mean_a": sum(a) / n,
            "mean_b": sum(b) / n,
            "mean_diff": sum(d) / n,
            "ci_low": percentile(means, 0.025),
            "ci_high": percentile(means, 0.975)}


def metric_value(line, labels, metric):
    """The metric for one run line, or None where it is not defined."""
    ranked = [e["chunk_id"] for e in line["final"]]
    lab = labels.get(line["question_id"], {})
    if metric == "nDCG@5":
        return binary_ndcg_at_k(ranked, lab, 5)
    if line["config"] != "full":
        return None
    return returned_set_precision(ranked, lab)


def main():
    args = parse_args()
    os.chdir(ROOT)
    questions = load_questions(args.questions)
    labels, sources = load_labels(args.labels)
    if not sources:
        sys.exit("ERROR: no final labels")
    agreement = load_agreement(args.agreement)
    qids = sorted(q for q in questions if questions[q]["type"] == "answerable")
    names = sorted({n for pair in PAIRS for n in pair})
    runs = {n: {ln["question_id"]: ln
                for ln in load_run(os.path.join(args.runs_dir, f"{n}.jsonl"), questions)}
            for n in names}

    results, undefined, per_q = [], [], []
    for first, second in PAIRS:
        for metric in METRICS:
            va = {q: metric_value(runs[first][q], labels, metric) for q in qids}
            vb = {q: metric_value(runs[second][q], labels, metric) for q in qids}
            both = [q for q in qids if va[q] is not None and vb[q] is not None]
            if not both:
                undefined.append(f"`{first}` vs `{second}`, {metric}")
                continue
            s = paired_summary([va[q] for q in both], [vb[q] for q in both])
            results.append((first, second, metric, s))
            per_q.append((first, second, metric, {q: va[q] - vb[q] for q in both}))

    flips = agreement["pool_estimate"]["binary_relevance_flips"]
    L = ["# Paired comparisons, answerable questions (development set)", "",
         "**Post hoc:** these comparisons were chosen after the metrics tables had been "
         "seen. They are descriptive, not a pre-registered test.", "",
         "Generated by `python scripts/compare.py` from `eval/runs/*.jsonl`, "
         "`eval/labels.csv` (`final_label`) and `eval/questions.csv`. Binary relevance "
         "(label >= 1). The 25 questions were used during development, so these are "
         "**development-set** numbers.", "",
         f"> **Label error:** an estimated ~{flips['estimate']:.0f} of "
         f"{agreement['pool_estimate']['pool_size']} LLM labels would flip between relevant "
         f"and not relevant under human review (95% CI {flips['ci95'][0]:.0f}-"
         f"{flips['ci95'][1]:.0f}). The sampled pairs carry the owner's decision, so the "
         f"final labels carry less error than this.", "",
         f"Difference = first run minus second. Win = the first run scores higher on that "
         f"question. 95% CI: percentile bootstrap over questions, {RESAMPLES:,} resamples, "
         f"seed {SEED}.", "",
         "| comparison | metric | n | first | second | mean diff | 95% CI | W / T / L "
         "| sign test p |",
         "|---|---|---|---|---|---|---|---|---|"]
    for first, second, metric, s in results:
        L.append(f"| {first} vs {second} | {metric} | {s['n']} | {s['mean_a']:.3f} | "
                 f"{s['mean_b']:.3f} | {s['mean_diff']:+.3f} | "
                 f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | "
                 f"{s['wins']} / {s['ties']} / {s['losses']} | {s['sign_p']:.3f} |")
    L += ["", "Sign test: exact two-sided binomial on wins vs losses, ties dropped.", "",
          "**The bootstrap interval is optimistic when most questions tie:** it resamples "
          "the few observed non-zero differences, so it can exclude zero while the sign "
          "test does not. Read the two together."]
    L += ["", "Not defined (returned-set precision exists only for runs of the `full` "
          "configuration):", ""]
    L += [f"- {u}" for u in undefined]
    L += ["", "## Per-question differences", "",
          "| question | " + " | ".join(f"{a} − {b}, {m}" for a, b, m, _ in per_q) + " |",
          "|---|" + "---|" * len(per_q)]
    for q in qids:
        L.append(f"| {q} | " + " | ".join(f"{d[q]:+.3f}" if q in d else "–"
                                          for *_, d in per_q) + " |")
    L += ["", "## Limits", "",
          "- The intervals reflect which questions were sampled, not label error.",
          "- Several intervals are reported with no correction for multiple comparisons.",
          "- The system was developed on these questions, including the cross-encoder "
          "cut-off used by `full`.", ""]
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
