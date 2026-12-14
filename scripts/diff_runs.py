"""Which questions' results differ between two sets of run files. No LLM calls.

    python scripts/diff_runs.py eval/rrf_fix/before eval/runs

For every run file name present in both directories, compares the two,
question by question: the final list (what the configuration returns; for
`full`, what reaches the LLM), its top 10 (what the labelled pool covers), and
the RRF stage.
"""
import argparse
import glob
import json
import os
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return {ln["question_id"]: ln for ln in map(json.loads, f)}


def ids(line, stage=None):
    entries = line["final"] if stage is None else line["stages"].get(stage, [])
    return [e["chunk_id"] for e in entries]


def diff(before, after):
    """{what: [question_id, ...]} for one pair of loaded run files."""
    if sorted(before) != sorted(after):
        raise ValueError("the two runs cover different questions")
    qids = sorted(before)
    final = [q for q in qids if ids(before[q]) != ids(after[q])]
    return {
        "final list": final,
        "final list, membership": [q for q in final
                                   if set(ids(before[q])) != set(ids(after[q]))],
        "top 10": [q for q in qids if ids(before[q])[:10] != ids(after[q])[:10]],
        "rrf stage": [q for q in qids if ids(before[q], "rrf") != ids(after[q], "rrf")],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before_dir")
    p.add_argument("after_dir")
    args = p.parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(args.after_dir, "*.jsonl"))
                   if os.path.exists(os.path.join(args.before_dir, os.path.basename(p))))
    if not paths:
        sys.exit("ERROR: the two directories have no run file name in common")
    for path in paths:
        name = os.path.basename(path)
        result = diff(load(os.path.join(args.before_dir, name)), load(path))
        print(name.removesuffix(".jsonl"))
        for what, qids in result.items():
            print(f"  {what + ':':<26} {len(qids):>2} questions  {', '.join(qids)}")


if __name__ == "__main__":
    main()
