"""Phase 5: the judges' inputs and outputs, and the human sample. No LLM calls here.

    python scripts/grounding_judge.py export-extract <folder>   # answers to split into claims
    python scripts/grounding_judge.py import-extract <folder>
    python scripts/grounding_judge.py export-label <folder>     # claims to label
    python scripts/grounding_judge.py import-label <folder>
    python scripts/grounding_judge.py sample                    # 30 claims for blind labelling

The judges are isolated subagents run with eval/grounding/judge_prompts.md.
Nothing here prints how the labels are distributed: the owner labels blind.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.answers import (CITED, LABEL_FIELDS, LABELS, read_answers, read_csv,  # noqa: E402
                         read_jsonl, read_passages, split_sentences, write_csv)
from src.grounding import (VARIANTS, build_item_claims, build_items,  # noqa: E402
                           build_units, draw_sample, read_variants, variant_claims)

DIR = "eval/grounding"
ITEMS = f"{DIR}/items.jsonl"
MEMBERSHIP = f"{DIR}/membership.csv"
SEGMENTS = f"{DIR}/segments.jsonl"
CLAIMS = f"{DIR}/claims.jsonl"
UNITS = f"{DIR}/units.jsonl"
CLAIM_LABELS = f"{DIR}/claim_labels.csv"
COVERAGE = f"{DIR}/coverage.csv"
SAMPLE = f"{DIR}/human_sample.csv"
MEMBERSHIP_FIELDS = ["variant", "question_id", "item_id"]
COVERAGE_FIELDS = ["item_id", "llm_states_missing", "llm_reason"]


def questions():
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def make_folder(folder):
    os.makedirs(os.path.join(folder, "in"), exist_ok=True)
    os.makedirs(os.path.join(folder, "out"), exist_ok=True)


def export_extract(folder):
    items, membership = build_items(read_variants())
    write_jsonl(ITEMS, items)
    write_csv(MEMBERSHIP, MEMBERSHIP_FIELDS, membership)
    q = questions()
    make_folder(folder)
    for item in items:
        write_json(os.path.join(folder, "in", f"item_{item['item_id'][1:]}.json"),
                   {"item_id": item["item_id"],
                    "question": q[item["question_id"]]["question"],
                    "sentences": [{"n": n, "text": s} for n, s in
                                  enumerate(split_sentences(item["answer"]), 1)]})
    print(f"{len(items)} distinct answers -> {folder}/in")


def import_extract(folder):
    items = read_jsonl(ITEMS)
    n_passages = {q: len(p) for q, p in read_passages(read_answers()).items()}
    segments = []
    for item in items:
        path = os.path.join(folder, "out", f"item_{item['item_id'][1:]}.jsonl")
        segments += [{"item_id": item["item_id"], **s} for s in read_jsonl(path)]
    claims = build_item_claims(items, n_passages, segments)   # checks every sentence
    units, claims = build_units(claims)
    write_jsonl(SEGMENTS, segments)
    write_jsonl(CLAIMS, claims)
    write_jsonl(UNITS, units)
    print(f"{len(claims)} claims, {len(units)} distinct units -> {CLAIMS}, {UNITS}")


def partial_items():
    q = questions()
    return [i for i in read_jsonl(ITEMS) if q[i["question_id"]]["type"] == "partial"]


def export_label(folder):
    passages = read_passages(read_answers())
    q = questions()
    units = read_jsonl(UNITS)
    make_folder(folder)
    qids = sorted({u["question_id"] for u in units})
    for qid in qids:
        mine = sorted((u for u in units if u["question_id"] == qid), key=lambda u: u["unit_id"])
        write_json(os.path.join(folder, "in", f"claims_{qid}.json"),
                   {"question_id": qid, "question": q[qid]["question"],
                    "passages": [{k: p[k] for k in ("n", "source", "page", "text")}
                                 for p in passages[qid]],
                    "claims": [{"claim_id": u["unit_id"], "claim": u["claim"],
                                "citations": u["citations"]} for u in mine]})
    cov = [{"item_id": i["item_id"], "question": q[i["question_id"]]["question"],
            "answer": i["answer"]} for i in partial_items()]
    write_json(os.path.join(folder, "in", "coverage.json"), cov)
    print(f"{len(units)} claims for {len(qids)} questions and {len(cov)} yes/no items "
          f"-> {folder}/in")


def import_label(folder):
    if os.path.exists(CLAIM_LABELS) and any(r["human_label"]
                                            for r in read_csv(CLAIM_LABELS, LABEL_FIELDS)):
        sys.exit(f"ERROR: {CLAIM_LABELS} already has human labels; not overwriting")
    units = read_jsonl(UNITS)
    out = []
    for qid in sorted({u["question_id"] for u in units}):
        out += read_jsonl(os.path.join(folder, "out", f"claims_{qid}.jsonl"))
    got = {r["claim_id"]: r for r in out}
    ids = sorted(u["unit_id"] for u in units)
    if len(out) != len(got) or sorted(got) != ids:
        sys.exit("ERROR: judge output does not cover every claim exactly once")
    bad = [i for i in ids if got[i]["label"] not in LABELS]
    bad += [u["unit_id"] for u in units
            if not u["citations"] and got[u["unit_id"]]["label"] == CITED]
    if bad:
        sys.exit(f"ERROR: invalid labels for {sorted(set(bad))}")
    cov = read_jsonl(os.path.join(folder, "out", "coverage.jsonl"))
    if sorted(r["item_id"] for r in cov) != sorted(i["item_id"] for i in partial_items()) \
            or any(r["states_missing"] not in ("yes", "no") for r in cov):
        sys.exit("ERROR: judge output for the yes/no items is incomplete or invalid")
    write_csv(CLAIM_LABELS, LABEL_FIELDS,
              [{"claim_id": i, "llm_label": got[i]["label"], "llm_reason": got[i]["reason"],
                "human_label": "", "notes": ""} for i in ids])
    write_csv(COVERAGE, COVERAGE_FIELDS,
              [{"item_id": r["item_id"], "llm_states_missing": r["states_missing"],
                "llm_reason": r["reason"]} for r in sorted(cov, key=lambda r: r["item_id"])])
    print(f"imported {len(ids)} claim labels and {len(cov)} yes/no labels")


def sample():
    if os.path.exists(CLAIM_LABELS) and any(r["human_label"]
                                            for r in read_csv(CLAIM_LABELS, LABEL_FIELDS)):
        sys.exit(f"ERROR: {CLAIM_LABELS} already has human labels; not redrawing")
    claims = read_jsonl(CLAIMS)
    membership = read_csv(MEMBERSHIP, MEMBERSHIP_FIELDS)
    llm = {r["claim_id"]: r["llm_label"] for r in read_csv(CLAIM_LABELS, LABEL_FIELDS)}
    qtype = {q: r["type"] for q, r in questions().items()}
    picked = draw_sample(membership, claims, llm, qtype)
    write_csv(SAMPLE, ["review_order", "claim_id"],
              [{"review_order": i, "claim_id": c} for i, c in enumerate(picked, 1)])
    for v in VARIANTS:
        print(f"  {v}: {len(variant_claims(v, membership, claims))} claims")
    qid = {c["unit_id"]: c["question_id"] for c in claims}
    by_type = Counter(qtype[qid[u]] for u in picked)
    print(f"{len(picked)} claims -> {SAMPLE} ({dict(sorted(by_type.items()))}, from "
          f"{len({qid[u] for u in picked})} questions)")


def main():
    steps = {"export-extract": export_extract, "import-extract": import_extract,
             "export-label": export_label, "import-label": import_label}
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=[*steps, "sample"])
    p.add_argument("folder", nargs="?")
    args = p.parse_args()
    if args.step != "sample" and not args.folder:
        p.error(f"{args.step} needs a folder")
    folder = os.path.abspath(args.folder) if args.folder else None
    os.chdir(ROOT)
    if args.step == "sample":
        sample()
    else:
        steps[args.step](folder)


if __name__ == "__main__":
    main()
