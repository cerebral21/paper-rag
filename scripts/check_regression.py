"""Evaluation regression check: retrieval only, `full` configuration, no LLM.

    python scripts/check_regression.py                 # runs retrieval on CPU, then checks
    python scripts/check_regression.py --run some.jsonl   # check an existing run file

Needs the chunk store and MiniLM collection (python ingest.py).

FAILS if any of these hold:
  1. a human-validated `full` metric on answerable or partial questions is more
     than --tol (0.005) below its value in eval/results/metrics.csv;
  2. any top-10 passage of the new run has no label in eval/labels.csv;
  3. any not-answerable question sends more passages to the LLM than in the
     committed eval/runs/full.jsonl.

It also lists, without failing on them, every question whose returned passages
differ from the committed run, and judged-pool chunks that are missing from the
chunk store (which would mean text extraction differs from the reference
environment). Under GitHub Actions the outcome is also written as an annotation.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from metrics import (aggregate, load_labels, load_questions, load_run,  # noqa: E402
                     validation_of)

GATED_TYPES = ("answerable", "partial")
TOL = 0.005


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="existing run file (default: run retrieval now)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--tol", type=float, default=TOL)
    p.add_argument("--committed-run", default="eval/runs/full.jsonl")
    p.add_argument("--committed-metrics", default="eval/results/metrics.csv")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--questions", default="eval/questions.csv")
    return p.parse_args()


def committed_values(path):
    """{(question_type, metric, k): value} for the gated rows of metrics.csv."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if (r["run"] == "full" and r["question_type"] in GATED_TYPES
                    and r["validation"] == "human_validated" and r["value"]):
                out[(r["question_type"], r["metric"], r["k"])] = float(r["value"])
    return out


def current_values(rows):
    """The same keys, from the rows scripts/metrics.aggregate() returns."""
    return {(r["question_type"], r["metric"], str(r["k"])): r["value"]
            for r in rows
            if r["question_type"] in GATED_TYPES
            and validation_of(r["metric"], r["relevance"]) == "human_validated"
            and r["value"] is not None}


def metric_failures(committed, current, tol=TOL):
    fails = []
    for key, old in sorted(committed.items()):
        name = f"{key[0]} {key[1]}@{key[2]}"
        new = current.get(key)
        if new is None:
            fails.append(f"{name}: committed {old:.6f}, now undefined")
        elif old - new > tol + 1e-9:
            fails.append(f"{name}: {old:.6f} -> {new:.6f} (drop {old - new:.6f} > {tol})")
    return fails


def unlabelled_top10(lines, labels):
    return [f"{ln['question_id']} rank {rank}: unlabelled chunk {e['chunk_id']}"
            for ln in lines
            for rank, e in enumerate(ln["final"][:10], start=1)
            if e["chunk_id"] not in labels.get(ln["question_id"], {})]


def not_answerable_increases(lines, committed_lines, questions):
    old = {ln["question_id"]: ln["n_final"] for ln in committed_lines}
    return [f"{ln['question_id']}: {old[ln['question_id']]} -> {ln['n_final']} passages to the LLM"
            for ln in lines
            if questions[ln["question_id"]]["type"] == "not_answerable"
            and ln["n_final"] > old[ln["question_id"]]]


def passage_differences(lines, committed_lines):
    """Questions whose returned chunk IDs differ from the committed run."""
    old = {ln["question_id"]: [e["chunk_id"] for e in ln["final"]] for ln in committed_lines}
    out = []
    for ln in lines:
        qid, new = ln["question_id"], [e["chunk_id"] for e in ln["final"]]
        if new == old[qid]:
            continue
        gone = [c for c in old[qid] if c not in new]
        added = [c for c in new if c not in old[qid]]
        what = f"removed {gone}, added {added}" if gone or added else "same passages, new order"
        out.append(f"{qid}: {what}")
    return out


def missing_pool_chunks(pool_path="eval/pool.jsonl", store_path=None):
    import config
    with open(store_path or config.CHUNK_STORE_PATH, encoding="utf-8") as f:
        have = {c["metadata"]["chunk_id"] for c in json.load(f)}
    with open(pool_path, encoding="utf-8") as f:
        pool = {r["chunk_id"] for r in map(json.loads, f)}
    return sorted(pool - have), len(pool), len(have)


def run_retrieval(device):
    out_dir = tempfile.mkdtemp(prefix="regression_run_")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_retrieval.py"),
                    "--config", "full", "--embed", "minilm", "--device", device,
                    "--out-dir", out_dir], check=True, cwd=ROOT)
    return os.path.join(out_dir, "full.jsonl")


def annotate(level, title, message):
    if os.environ.get("GITHUB_ACTIONS"):
        escaped = message.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::{level} title={title}::{escaped}")


def section(title, items):
    return [f"{title}: {len(items)}"] + [f"  {x}" for x in items]


def main():
    args = parse_args()
    os.chdir(ROOT)
    run_path = args.run or run_retrieval(args.device)
    questions = load_questions(args.questions)
    labels, _ = load_labels(args.labels)
    lines = load_run(run_path, questions)
    committed_lines = load_run(args.committed_run, questions)
    rows, _ = aggregate("full", lines, labels, questions)
    committed = committed_values(args.committed_metrics)
    if not committed:
        sys.exit(f"ERROR: no gated rows in {args.committed_metrics}")

    drops = metric_failures(committed, current_values(rows), args.tol)
    unlabelled = unlabelled_top10(lines, labels)
    increases = not_answerable_increases(lines, committed_lines, questions)
    differences = passage_differences(lines, committed_lines)
    missing, n_pool, n_store = missing_pool_chunks()

    report = []
    report += section(f"metric drops > {args.tol} ({len(committed)} metrics checked)", drops)
    report += section("unlabelled top-10 passages", unlabelled)
    report += section("not-answerable questions sending more passages", increases)
    report += section("questions whose returned passages differ from the committed run "
                      "(informational)", differences)
    report.append(f"chunk store: {n_store} chunks; judged-pool chunks missing from it: "
                  f"{len(missing)} of {n_pool}" + (f" {missing}" if missing else ""))
    failed = bool(drops or unlabelled or increases)
    report.append(f"REGRESSION CHECK: {'FAIL' if failed else 'PASS'}")
    text = "\n".join(report)
    print("\n" + text)
    annotate("error" if failed else "notice", "Regression check", text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
