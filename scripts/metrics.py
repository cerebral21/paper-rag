"""Compute retrieval metrics from run files and final labels. No LLM calls.

    python scripts/metrics.py                       # all eval/runs/*.jsonl

Inputs
    eval/runs/*.jsonl     run files from scripts/run_retrieval.py
    eval/labels.csv       graded labels; only `final_label` is used
    eval/questions.csv    question_id, question, type
                          (type: answerable | partial | not_answerable)
    results_25_final/     committed answers of the current system, for
                          answer-level abstention

Outputs
    eval/results/metrics.csv   long format, one row per run x type x metric
    eval/results/metrics.md    tables by question type

Definitions are in src/metrics.py. Every binary metric is reported at two
relevance thresholds: lenient (label >= 1, primary) and strict (label == 2).
Recall is pooled recall. Recall, MRR and nDCG are not reported for
not-answerable questions.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics import (LENIENT, STRICT, is_abstention, judged_at_k,  # noqa: E402
                         mean_defined, mrr_at_k, ndcg_at_k, precision_at_k,
                         recall_at_k, returned_set_precision)

KS = (1, 3, 5, 10)
TYPES = ("answerable", "partial", "not_answerable")
THRESHOLDS = {"lenient": LENIENT, "strict": STRICT}
RUN_ORDER = ("dense", "bm25", "hybrid_rrf", "full")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run files (default: eval/runs/*.jsonl)")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--questions", default="eval/questions.csv")
    p.add_argument("--baseline-dir", default="results_25_final")
    p.add_argument("--out-dir", default="eval/results")
    return p.parse_args()


# ---------------------------------------------------------------- loading

def load_questions(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. It must list question_id, question, type "
                 f"for every question (type: {', '.join(TYPES)}).")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    qs = {}
    for r in rows:
        if r["type"] not in TYPES:
            sys.exit(f"ERROR: {path}: {r['question_id']} has type {r['type']!r}")
        qs[r["question_id"]] = r
    return qs


def load_labels(path):
    """{question_id: {chunk_id: final_label}} for rows with a final_label."""
    labels, sources, seen = {}, {}, set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["question_id"], r["chunk_id"])
            if key in seen:
                sys.exit(f"ERROR: duplicate label for {key} in {path}")
            seen.add(key)
            fl = (r.get("final_label") or "").strip()
            if fl == "":
                continue
            if fl not in ("0", "1", "2"):
                sys.exit(f"ERROR: {key}: final_label {fl!r} is not 0/1/2")
            labels.setdefault(r["question_id"], {})[r["chunk_id"]] = int(fl)
            src = (r.get("label_source") or "unknown").strip() or "unknown"
            sources[src] = sources.get(src, 0) + 1
    return labels, sources


def load_run(path, questions):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(ln) for ln in f if ln.strip()]
    ids = [ln["question_id"] for ln in lines]
    if sorted(ids) != sorted(questions):
        sys.exit(f"ERROR: {path} covers {len(ids)} questions; expected exactly "
                 f"those in the questions file")
    for ln in lines:
        if ln["question"] != questions[ln["question_id"]]["question"]:
            sys.exit(f"ERROR: {path} {ln['question_id']}: question text differs "
                     f"from the questions file")
    return lines


def baseline_answers(baseline_dir, questions):
    """{question_id: (n_passages, abstained, first 90 chars of answer)}."""
    out = {}
    for qid in questions:
        i = int(qid[1:])
        files = glob.glob(os.path.join(baseline_dir, f"{i:02d}_*.txt"))
        if len(files) != 1:
            sys.exit(f"ERROR: expected one baseline file for {qid}, found {files}")
        text = open(files[0], encoding="utf-8").read()
        n = int(re.search(r"^Retrieved (\d+) passages", text, re.M).group(1))
        answer = text.split("\nANSWER:\n", 1)[1]
        out[qid] = (n, is_abstention(answer), " ".join(answer.split())[:90])
    return out


# ------------------------------------------------------------ computation

def per_question(line, labels):
    ranked = [e["chunk_id"] for e in line["final"]]
    lab = labels.get(line["question_id"], {})
    m = {"n_final": line["n_final"], "latency_total": line["latency_ms"]["total"]}
    for k in KS:
        m[("ndcg", "graded", k)] = ndcg_at_k(ranked, lab, k)
        m[("judged", "-", k)] = judged_at_k(ranked, lab, k)
        for tname, t in THRESHOLDS.items():
            m[("precision", tname, k)] = precision_at_k(ranked, lab, k, t)
            m[("recall_pooled", tname, k)] = recall_at_k(ranked, lab, k, t)
    for tname, t in THRESHOLDS.items():
        m[("mrr", tname, 10)] = mrr_at_k(ranked, lab, 10, t)
        if line["config"] == "full":
            m[("returned_set_precision", tname, "-")] = returned_set_precision(ranked, lab, t)
    m["judged_hits10"] = sum(c in lab for c in ranked[:10])
    m["judged_den10"] = len(ranked[:10])
    return m


EXCLUDED_FOR_NA = ("recall_pooled", "mrr", "ndcg")


def aggregate(run_name, lines, labels, questions):
    rows = []
    meta = lines[0]["run"]
    per_q = {ln["question_id"]: per_question(ln, labels) for ln in lines}
    metric_keys = [k for k in next(iter(per_q.values())) if isinstance(k, tuple)]
    for qtype in TYPES:
        qids = [q for q in per_q if questions[q]["type"] == qtype]
        base = {"run": run_name, "config": lines[0]["config"],
                "embedding_model": meta["embedding_model"], "device": meta["device"],
                "question_type": qtype, "n_questions": len(qids)}
        for key in metric_keys:
            metric, rel, k = key
            if qtype == "not_answerable" and metric in EXCLUDED_FOR_NA:
                continue
            value, n = mean_defined([per_q[q][key] for q in qids])
            rows.append({**base, "metric": metric, "relevance": rel, "k": k,
                         "value": value, "n_defined": n})
        n_final = [per_q[q]["n_final"] for q in qids]
        lat = [per_q[q]["latency_total"] for q in qids]
        extra = [("mean_passages_returned", float(statistics.mean(n_final)) if qids else None),
                 ("retrieval_abstentions", sum(n == 0 for n in n_final)),
                 ("median_latency_total_ms", statistics.median(lat) if qids else None)]
        for metric, value in extra:
            rows.append({**base, "metric": metric, "relevance": "-", "k": "-",
                         "value": value, "n_defined": len(qids)})
    hits = sum(m["judged_hits10"] for m in per_q.values())
    den = sum(m["judged_den10"] for m in per_q.values())
    judged10 = hits / den if den else None
    return rows, judged10


# ----------------------------------------------------------------- output

def fmt(v, digits=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def lookup(rows, run, qtype, metric, rel, k):
    for r in rows:
        if (r["run"], r["question_type"], r["metric"], r["relevance"], str(r["k"])) == \
                (run, qtype, metric, rel, str(k)):
            return r["value"]
    return None


def write_markdown(path, rows, runs, judged, sources, n_labels, answers, questions):
    L = []
    L.append("# Retrieval metrics (development set)")
    L.append("")
    L.append("Generated by `python scripts/metrics.py` from `eval/runs/*.jsonl`, "
             "`eval/labels.csv` (`final_label` only) and `eval/questions.csv`. "
             "The 25 questions were used during development, so these are "
             "**development-set** numbers, not a held-out test.")
    L.append("")
    L.append(f"Labels used: {n_labels} judged pairs "
             f"({', '.join(f'{k}: {v}' for k, v in sorted(sources.items())) or 'none'}).")
    if n_labels == 0:
        L.append("")
        L.append("> **NO LABELS YET.** Every passage counts as non-relevant, so all "
                 "precision values are 0 and recall, MRR and nDCG are undefined (–). "
                 "These tables show the format only.")
    flagged = [r for r in runs if judged[r] is None or judged[r] < 1.0]
    if flagged:
        L.append("")
        L.append("> **Incomplete judgements:** judged@10 < 100% for "
                 + ", ".join(f"`{r}` ({fmt(judged[r] * 100 if judged[r] is not None else None, 1)}%)"
                             for r in flagged)
                 + ". Unlabelled passages count as non-relevant, so these runs are "
                 "under-estimated.")
    L.append("")
    L.append("Recall is **pooled recall**: relative to all relevant passages found "
             "in the judged pool, not to every relevant passage in the corpus. "
             "Lenient = label >= 1 (primary); strict = label = 2. nDCG uses gain "
             "2^label - 1 with the ideal ranking built from the whole judged pool. "
             "RSP = precision of the returned set (the passages that reach the LLM; "
             "`full` only). Precision@k divides by k.")
    for qtype in TYPES:
        qn = sum(1 for q in questions.values() if q["type"] == qtype)
        L.append("")
        L.append(f"## {qtype.replace('_', ' ').capitalize()} questions (n = {qn})")
        for tname in ("lenient", "strict"):
            cols = [("precision", tname, k) for k in KS]
            if qtype != "not_answerable":
                cols += [("recall_pooled", tname, k) for k in KS] + [("mrr", tname, 10)]
                if tname == "lenient":
                    cols += [("ndcg", "graded", k) for k in KS]
            cols += [("returned_set_precision", tname, "-")]
            short = {"precision": "P", "recall_pooled": "R", "mrr": "MRR",
                     "ndcg": "nDCG", "returned_set_precision": "RSP"}
            head = [f"{short[m]}@{k}" if k != "-" else short[m] for m, _, k in cols]
            L.append("")
            L.append(f"**{tname.capitalize()}**" + (" (primary)" if tname == "lenient" else ""))
            L.append("")
            extra = ["judged@10", "median ms"] if tname == "lenient" else []
            L.append("| run | " + " | ".join(head + extra) + " |")
            L.append("|---|" + "---|" * (len(head) + len(extra)))
            for run in runs:
                vals = [fmt(lookup(rows, run, qtype, m, rel, k)) for m, rel, k in cols]
                if tname == "lenient":
                    vals += [fmt(lookup(rows, run, qtype, "judged", "-", 10)),
                             fmt(lookup(rows, run, qtype, "median_latency_total_ms",
                                        "-", "-"), 1)]
                L.append(f"| {run} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("## Abstention and passages sent to the LLM")
    L.append("")
    L.append("Retrieval-level abstention = zero passages survive the cut-off, so no "
             "LLM call is made (`full` only; other configurations always return a "
             "fixed-length list). Answer-level abstention is parsed from the "
             f"committed answers in `results_25_final/` (current system, no new LLM "
             f"calls): the answer starts with \"I don't have enough information in "
             f"the provided documents\".")
    L.append("")
    L.append("| question type | n | mean passages to LLM (`full`) | retrieval abstentions | "
             "answer abstentions (results_25_final) |")
    L.append("|---|---|---|---|---|")
    frun = "full" if "full" in runs else None
    for qtype in TYPES:
        qids = [q for q in questions if questions[q]["type"] == qtype]
        L.append(f"| {qtype} | {len(qids)} | "
                 f"{fmt(lookup(rows, frun, qtype, 'mean_passages_returned', '-', '-'), 2)} | "
                 f"{fmt(lookup(rows, frun, qtype, 'retrieval_abstentions', '-', '-'))} | "
                 f"{sum(answers[q][1] for q in qids)} |")
    L.append("")
    L.append("Per question (abstentions only):")
    L.append("")
    for q in sorted(answers):
        n, abst, _ = answers[q]
        if abst:
            how = "no passages, fixed message (no LLM call)" if n == 0 else "LLM abstained"
            L.append(f"- {q} ({questions[q]['type']}): retrieved {n}, {how}")
    L.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


def main():
    args = parse_args()
    os.chdir(ROOT)
    questions = load_questions(args.questions)
    labels, sources = load_labels(args.labels)
    n_labels = sum(len(v) for v in labels.values())
    paths = args.runs or glob.glob("eval/runs/*.jsonl")
    if not paths:
        sys.exit("ERROR: no run files")
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    order = {n: i for i, n in enumerate(RUN_ORDER)}
    paths = [p for _, p in sorted(zip(names, paths), key=lambda t: (order.get(t[0], 99), t[0]))]

    all_rows, judged, runs = [], {}, []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        lines = load_run(p, questions)
        rows, j10 = aggregate(name, lines, labels, questions)
        all_rows += rows
        judged[name] = j10
        runs.append(name)
    answers = baseline_answers(args.baseline_dir, questions)

    if "full" in runs:
        full = {json.loads(ln)["question_id"]: json.loads(ln)["n_final"]
                for ln in open("eval/runs/full.jsonl", encoding="utf-8")}
        mism = [q for q in answers if answers[q][0] != full.get(q)]
        if mism:
            print(f"WARNING: passage counts in {args.baseline_dir} differ from "
                  f"eval/runs/full.jsonl for {mism}; answer-level abstention refers "
                  f"to the committed baseline system")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "metrics.csv")
    fields = ["run", "config", "embedding_model", "device", "question_type", "metric",
              "relevance", "k", "value", "n_defined", "n_questions"]
    judged_rows = [{"run": r, "config": "", "embedding_model": "", "device": "",
                    "question_type": "all", "metric": "judged_pooled", "relevance": "-",
                    "k": 10, "value": judged[r], "n_defined": "", "n_questions": len(questions)}
                   for r in runs]
    ans_rows = []
    for qtype in TYPES:
        qids = [q for q in questions if questions[q]["type"] == qtype]
        ans_rows.append({"run": "results_25_final", "config": "full", "embedding_model": "",
                         "device": "", "question_type": qtype,
                         "metric": "answer_abstentions", "relevance": "-", "k": "-",
                         "value": sum(answers[q][1] for q in qids), "n_defined": len(qids),
                         "n_questions": len(qids)})
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in all_rows + judged_rows + ans_rows:
            w.writerow({k: ("" if r.get(k) is None else
                            (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]))
                        for k in fields})
    md_path = os.path.join(args.out_dir, "metrics.md")
    write_markdown(md_path, all_rows, runs, judged, sources, n_labels, answers, questions)

    print(f"labels used: {n_labels} | runs: {', '.join(runs)}")
    for r in runs:
        flag = "" if judged[r] is not None and judged[r] >= 1.0 else "   <-- FLAG: judged@10 < 100%"
        print(f"  {r:<12} judged@10 = {fmt(judged[r] * 100 if judged[r] is not None else None, 1)}%{flag}")
    print(f"wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
