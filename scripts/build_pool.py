"""Build the judging pool and export it for blind labelling. No LLM calls.

    python scripts/build_pool.py

Pool = union of the top 10 of each run file's `final` list, over every run file
in eval/runs/ (the four ablation runs plus dense/full for each extra embedding
model), deduplicated on (question_id, chunk_id).

Outputs
    eval/pool.jsonl             one line per pair: question_id, question, chunk_id,
                                text. Shuffled with POOL_SEED. Nothing about runs,
                                ranks or scores. THIS (plus the rubric) is the only
                                input the labelling subagent may see.
    eval/pool_provenance.json   which runs retrieved each pair and at which rank,
                                the run files' hashes and the seed. Never shown to
                                the judge.

Checks: every run file covers the same questions and was built from the same
chunk store (same sha256), and every collection uses the same distance metric.
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_common import check_spaces, file_sha256  # noqa: E402

POOL_SEED = 20261205
DEPTH = 10
EXPECTED_RUNS = {"dense", "bm25", "hybrid_rrf", "full",
                 "dense__bge-base", "full__bge-base", "dense__bge-large",
                 "full__bge-large", "dense__e5-large", "full__e5-large"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="eval/runs")
    p.add_argument("--questions", default="eval/questions.csv",
                   help="optional; adds the per-type breakdown when present")
    p.add_argument("--out", default="eval/pool.jsonl")
    p.add_argument("--provenance", default="eval/pool_provenance.json")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    import config

    paths = sorted(glob.glob(os.path.join(args.runs_dir, "*.jsonl")))
    names = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
    missing = EXPECTED_RUNS - set(names)
    if missing:
        sys.exit(f"ERROR: missing run files: {sorted(missing)}")
    extra = set(names) - EXPECTED_RUNS
    if extra:
        sys.exit(f"ERROR: unexpected run files (not part of the agreed pool): {sorted(extra)}")

    store_hash = file_sha256(config.CHUNK_STORE_PATH)
    with open(config.CHUNK_STORE_PATH, encoding="utf-8") as f:
        text_by_id = {c["metadata"]["chunk_id"]: c["content"] for c in json.load(f)}
    spaces = check_spaces(require=tuple(config.EMBEDDING_MODELS))

    question_text, pairs = {}, defaultdict(list)
    for name in sorted(names):
        with open(names[name], encoding="utf-8") as f:
            lines = [json.loads(ln) for ln in f if ln.strip()]
        if sorted(ln["question_id"] for ln in lines) != [f"q{i:02d}" for i in range(1, 26)]:
            sys.exit(f"ERROR: {name} does not hold exactly one line for each of q01-q25")
        for ln in lines:
            if ln["run"]["chunk_store_sha256"] != store_hash:
                sys.exit(f"ERROR: {name} was built from a different chunk store")
            qid = ln["question_id"]
            if question_text.setdefault(qid, ln["question"]) != ln["question"]:
                sys.exit(f"ERROR: {name} {qid}: question text differs between runs")
            for rank, e in enumerate(ln["final"][:DEPTH], start=1):
                if e["chunk_id"] not in text_by_id:
                    sys.exit(f"ERROR: {name} {qid}: chunk {e['chunk_id']} not in chunk store")
                pairs[(qid, e["chunk_id"])].append({"run": name, "rank": rank})
    if len(question_text) != 25:
        sys.exit(f"ERROR: expected 25 questions, found {len(question_text)}")

    # ---- pool size first
    per_q = Counter(q for q, _ in pairs)
    print(f"POOL SIZE: {len(pairs)} (question, chunk) pairs from {len(names)} run files, "
          f"top {DEPTH} of each run's final list")
    print("per question: " + ", ".join(f"{q}={per_q[q]}" for q in sorted(question_text)))
    if os.path.exists(args.questions):
        with open(args.questions, encoding="utf-8", newline="") as f:
            qtype = {r["question_id"]: r["type"] for r in csv.DictReader(f)}
        by_type = Counter(qtype[q] for q, _ in pairs)
        print("per type: " + ", ".join(f"{t}={n}" for t, n in sorted(by_type.items())))
    else:
        print(f"per type: not available ({args.questions} missing)")
    contrib = Counter(p["run"] for prov in pairs.values() for p in prov)
    only = Counter(prov[0]["run"] for prov in pairs.values() if len(prov) == 1)
    print("pairs per run (top-10 entries, and pairs only that run found):")
    for name in sorted(names):
        print(f"  {name:<18} {contrib[name]:>4}  unique {only[name]:>3}")

    # ---- export (shuffled, blind)
    keys = sorted(pairs)
    random.Random(POOL_SEED).shuffle(keys)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for qid, cid in keys:
            f.write(json.dumps({"question_id": qid, "question": question_text[qid],
                                "chunk_id": cid, "text": text_by_id[cid]},
                               ensure_ascii=False) + "\n")
    prov = {
        "seed": POOL_SEED,
        "depth": DEPTH,
        "chunk_store_sha256": store_hash,
        "collection_spaces": spaces,
        "run_files": {n: file_sha256(names[n]) for n in sorted(names)},
        "pool_size": len(pairs),
        "pairs": {f"{q}|{c}": pairs[(q, c)] for q, c in sorted(pairs)},
    }
    with open(args.provenance, "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=1)
    print(f"wrote {args.out} ({len(keys)} lines, shuffled with seed {POOL_SEED}) "
          f"and {args.provenance}")


if __name__ == "__main__":
    main()
