"""Human-vs-LLM agreement on the validation sample. No LLM calls.

    python scripts/agreement.py

Run after the blind pass (scripts/review.py) and BEFORE adjudication. Uses
human_label (the blind label), never final_label, so the result does not
change after adjudication.

Reports, on the 100-pair sample:
- raw agreement (0/1/2)
- binary Cohen's kappa, lenient (label >= 1): THE PRE-REGISTERED METRIC,
  threshold 0.70 (CLAUDE.md Phase 2, step 7)
- binary kappa, strict (label = 2); quadratic-weighted kappa; confusion matrix
- disagreement rate per stratum (graded and binary)
- a pool-weighted (stratified) estimate of how many of the pool's LLM labels
  would change under human review (interval choice fixed before any human
  labels existed):
    point estimate = sum_h N_h * k_h / n_h
    PRIMARY 95% interval (standard stratified sampling, Agresti-Coull):
      per random stratum  p~_h = (k_h + 2) / (n_h + 4)
                          var_h = p~_h (1 - p~_h) / (n_h + 4) * (N_h - n_h) / (N_h - 1)
      interval = sum_h N_h p~_h  +/- 1.96 * sqrt(sum_h N_h^2 var_h)
      (centred on the adjusted proportions, so it is not symmetric around the
      point estimate; clipped to [0, pool size])
    SECONDARY conservative bound (Bonferroni-Wilson):
      [sum_h N_h * L_h, sum_h N_h * U_h], [L_h, U_h] a Wilson interval at
      confidence 1 - 0.05/H over the H random strata; coverage >= 95% by the
      union bound; no finite-population correction.
  In both, census strata (n = N) are counted exactly with no variance, and
  0 disagreements out of n still yields a positive upper bound.

Writes eval/results/agreement.json and eval/results/agreement.md.
"""
import argparse
import csv
import json
import math
import os
import sys
from statistics import NormalDist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics import (binary_kappa, confusion_matrix, raw_agreement,  # noqa: E402
                         weighted_kappa)

THRESHOLD = 0.70  # pre-registered in CLAUDE.md; do not change after seeing results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", default="eval/human_sample.csv")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--out-dir", default="eval/results")
    return p.parse_args()


def wilson(k, n, z):
    """Wilson score interval for a proportion k/n at normal quantile z."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    zz = z * z / n
    centre = (p + zz / 2) / (1 + zz)
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n)) / (1 + zz)
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified_agresti_coull(strata, flag, alpha=0.05):
    """Primary interval: (point estimate, lower, upper) for the pool total of `flag`.

    Point estimate: sum_h N_h k_h/n_h. Interval: stratified normal approximation
    with Agresti-Coull proportions (k+2)/(n+4) and the finite-population
    correction (N-n)/(N-1), centred on sum_h N_h p~_h, clipped to [0, sum N_h].
    Census strata are exact.
    """
    z = NormalDist().inv_cdf(1 - alpha / 2)
    est = centre = var = 0.0
    pool = 0
    for s in strata.values():
        n, N = len(s["pairs"]), s["pool_size"]
        k = sum(flag(x) for x in s["pairs"])
        est += N * k / n
        pool += N
        if n >= N:
            centre += k
            continue
        pt = (k + 2) / (n + 4)
        fpc = (N - n) / (N - 1)
        centre += N * pt
        var += N * N * pt * (1 - pt) / (n + 4) * fpc
    half = z * math.sqrt(var)
    return est, max(0.0, centre - half), min(float(pool), centre + half)


def bonferroni_wilson_bound(strata, flag, alpha=0.05):
    """Secondary conservative bound for the pool total of `flag` (a 0/1 function).

    Returns (point estimate, lower, upper). The interval sums per-stratum
    Wilson bounds at confidence 1 - alpha/H (Bonferroni over the H strata
    sampled at random), so it covers the total with probability >= 1 - alpha.
    Census strata (sample = whole stratum) are exact.
    """
    sampled = [s for s in strata.values() if len(s["pairs"]) < s["pool_size"]]
    z = NormalDist().inv_cdf(1 - alpha / (2 * len(sampled))) if sampled else 0.0
    est = lo = hi = 0.0
    for s in strata.values():
        n, N = len(s["pairs"]), s["pool_size"]
        k = sum(flag(x) for x in s["pairs"])
        est += N * k / n
        if n >= N:
            lo += k
            hi += k
        else:
            low, up = wilson(k, n, z)
            lo += N * low
            hi += N * up
    return est, lo, hi


def fmt(x, d=3):
    return "undefined" if x is None else f"{x:.{d}f}"


def main():
    args = parse_args()
    os.chdir(ROOT)
    with open(args.sample, encoding="utf-8", newline="") as f:
        sample = list(csv.DictReader(f))
    with open(args.labels, encoding="utf-8", newline="") as f:
        labels = {(r["question_id"], r["chunk_id"]): r for r in csv.DictReader(f)}
    pool_n = len(labels)

    missing = [s for s in sample if labels[(s["question_id"], s["chunk_id"])]["human_label"] == ""]
    if missing:
        sys.exit(f"ERROR: blind pass not finished: {len(missing)} of {len(sample)} "
                 f"sample pairs have no human_label")

    pairs = []
    strata = {}
    for s in sample:
        r = labels[(s["question_id"], s["chunk_id"])]
        x = {"q": s["question_id"], "c": s["chunk_id"], "llm": int(r["llm_label"]),
             "human": int(r["human_label"]), "stratum": s["stratum"]}
        pairs.append(x)
        st = strata.setdefault(s["stratum"], {"pool_size": int(s["stratum_pool_size"]),
                                              "selection": s["selection"], "pairs": []})
        st["pairs"].append(x)
    sampled_pool = sum(s["pool_size"] for s in strata.values())
    if sampled_pool != pool_n:
        print(f"WARNING: strata cover {sampled_pool} pool pairs, labels file has {pool_n}")

    h = [x["human"] for x in pairs]
    m = [x["llm"] for x in pairs]
    res = {
        "n": len(pairs),
        "raw_agreement": raw_agreement(h, m),
        "binary_raw_agreement_lenient": raw_agreement([v >= 1 for v in h], [v >= 1 for v in m]),
        "binary_kappa_lenient": binary_kappa(h, m, 1),
        "binary_kappa_strict": binary_kappa(h, m, 2),
        "quadratic_weighted_kappa": weighted_kappa(h, m),
        "confusion_matrix_human_rows_llm_cols": confusion_matrix(h, m),
        "threshold": THRESHOLD,
    }
    bk = res["binary_kappa_lenient"]
    res["threshold_met"] = bk is not None and bk >= THRESHOLD

    per = {}
    for name, s in sorted(strata.items()):
        n = len(s["pairs"])
        per[name] = {"pool_size": s["pool_size"], "sample_size": n, "selection": s["selection"],
                     "graded_disagreements": sum(x["human"] != x["llm"] for x in s["pairs"]),
                     "binary_disagreements": sum((x["human"] >= 1) != (x["llm"] >= 1)
                                                 for x in s["pairs"])}
    res["per_stratum"] = per
    res["pool_estimate"] = {"pool_size": pool_n}
    for name, fl in (("graded_changes", lambda x: x["human"] != x["llm"]),
                     ("binary_relevance_flips", lambda x: (x["human"] >= 1) != (x["llm"] >= 1))):
        est, lo, hi = stratified_agresti_coull(strata, fl)
        _, clo, chi = bonferroni_wilson_bound(strata, fl)
        res["pool_estimate"][name] = {"estimate": est, "ci95": [lo, hi],
                                      "conservative_bound": [clo, chi]}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "agreement.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=2)

    cm = res["confusion_matrix_human_rows_llm_cols"]
    L = ["# Human vs LLM relevance labels (validation sample)", "",
         "Generated by `python scripts/agreement.py` from `eval/human_sample.csv` and the "
         "blind `human_label` column of `eval/labels.csv` (before adjudication). "
         "Development-set questions.", "",
         f"Sample: {res['n']} pairs, stratified by question type x LLM label "
         f"(`scripts/draw_sample.py`).", "",
         "| statistic | value |", "|---|---|",
         f"| raw agreement (0/1/2) | {fmt(res['raw_agreement'])} |",
         f"| raw agreement, binary (>= 1) | {fmt(res['binary_raw_agreement_lenient'])} |",
         f"| **binary Cohen's kappa, lenient (>= 1), pre-registered** | **{fmt(bk)}** |",
         f"| binary Cohen's kappa, strict (= 2) | {fmt(res['binary_kappa_strict'])} |",
         f"| quadratic-weighted kappa (0/1/2) | {fmt(res['quadratic_weighted_kappa'])} |", "",
         f"Pre-registered threshold: binary kappa >= {THRESHOLD:.2f} -> "
         f"**{'MET' if res['threshold_met'] else 'NOT MET'}**.", "",
         "Confusion matrix (rows = human, columns = LLM):", "",
         "| human \\ LLM | 0 | 1 | 2 |", "|---|---|---|---|"]
    L += [f"| {i} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]
    L += ["", "Disagreements per stratum (stratum = question type | LLM label):", "",
          "| stratum | pool | sample | selection | graded disagreements | binary disagreements |",
          "|---|---|---|---|---|---|"]
    for name, s in per.items():
        L.append(f"| {name} | {s['pool_size']} | {s['sample_size']} | {s['selection']} | "
                 f"{s['graded_disagreements']} ({s['graded_disagreements'] / s['sample_size']:.0%}) | "
                 f"{s['binary_disagreements']} ({s['binary_disagreements'] / s['sample_size']:.0%}) |")
    pe = res["pool_estimate"]
    n_random = sum(1 for s in per.values() if s["selection"] != "census")
    L += ["", f"Pool-weighted estimate for all {pool_n} pool pairs. Point estimate: "
          "sum over strata of pool size x observed disagreement rate. 95% interval "
          "(primary): standard stratified-sampling interval with Agresti-Coull "
          "proportions (k+2)/(n+4) and finite-population correction, normal "
          "approximation, centred on the adjusted proportions. Conservative bound "
          f"(secondary): summed Wilson bounds at confidence 1 - 0.05/{n_random} "
          f"(Bonferroni over the {n_random} randomly sampled strata). Census strata are "
          "exact in both.", "",
          "| quantity | point estimate | 95% interval | conservative bound |",
          "|---|---|---|---|"]
    for name, label in (("graded_changes", "LLM labels that would change (0/1/2)"),
                        ("binary_relevance_flips", "relevance flips (>= 1 vs 0)")):
        q = pe[name]
        L.append(f"| {label} | {q['estimate']:.0f} | {q['ci95'][0]:.0f}-{q['ci95'][1]:.0f} | "
                 f"{q['conservative_bound'][0]:.0f}-{q['conservative_bound'][1]:.0f} |")
    L.append("")
    with open(os.path.join(args.out_dir, "agreement.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    if not res["threshold_met"]:
        print("\nTHRESHOLD NOT MET. Stop: the owner decides whether to label more or the "
              "whole pool. Do not lower the threshold.")


if __name__ == "__main__":
    main()
