"""Prepare the LLM judge's input, import its labels, draw the human sample. No LLM calls here.

    python scripts/answer_judge.py export <folder>   # input files for the judge
    python scripts/answer_judge.py import <folder>   # its labels -> eval/answers/*.csv
    python scripts/answer_judge.py sample            # 40 claims for blind labelling

None of these prints how the labels are distributed: the owner labels blind.
The judge itself is an isolated subagent run with eval/answers/judge_prompt.md.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.answers import (CITED, COVERAGE_FIELDS, LABEL_FIELDS, LABELS,  # noqa: E402
                         draw_sample, read_answers, read_csv, read_jsonl, read_passages,
                         write_csv)

DIR = "eval/answers"
CLAIM_LABELS = f"{DIR}/claim_labels.csv"
COVERAGE = f"{DIR}/partial_coverage.csv"
SAMPLE = f"{DIR}/human_sample.csv"


def question_types():
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def export(folder):
    answers = read_answers()
    passages = read_passages(answers)
    questions = question_types()
    claims = read_jsonl(f"{DIR}/claims.jsonl")
    os.makedirs(os.path.join(folder, "in"), exist_ok=True)
    os.makedirs(os.path.join(folder, "out"), exist_ok=True)
    qids = sorted({c["question_id"] for c in claims})
    for q in qids:
        item = {"question_id": q, "question": questions[q]["question"],
                "passages": [{k: p[k] for k in ("n", "source", "page", "text")}
                             for p in passages[q]],
                "claims": [{k: c[k] for k in ("claim_id", "claim", "citations")}
                           for c in claims if c["question_id"] == q]}
        with open(os.path.join(folder, "in", f"claims_{q}.json"), "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, indent=1)
    cov = [{"question_id": q, "question": questions[q]["question"],
            "answer": answers[q]["answer"]}
           for q in qids if questions[q]["type"] == "partial"]
    with open(os.path.join(folder, "in", "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, ensure_ascii=False, indent=1)
    print(f"{len(claims)} claims for {len(qids)} questions and {len(cov)} yes/no items "
          f"-> {folder}/in")


def import_labels(folder):
    for path, column in ((CLAIM_LABELS, "human_label"), (COVERAGE, "human_states_missing")):
        fields = LABEL_FIELDS if path == CLAIM_LABELS else COVERAGE_FIELDS
        if os.path.exists(path) and any(r[column] for r in read_csv(path, fields)):
            sys.exit(f"ERROR: {path} already has human labels; not overwriting")
    claims = read_jsonl(f"{DIR}/claims.jsonl")
    out = []
    for q in sorted({c["question_id"] for c in claims}):
        out += read_jsonl(os.path.join(folder, "out", f"claims_{q}.jsonl"))
    got = {r["claim_id"]: r for r in out}
    ids = [c["claim_id"] for c in claims]
    if len(out) != len(got) or sorted(got) != sorted(ids):
        sys.exit("ERROR: judge output does not cover every claim exactly once")
    bad = [i for i in ids if got[i]["label"] not in LABELS]
    bad += [c["claim_id"] for c in claims
            if not c["citations"] and got[c["claim_id"]]["label"] == CITED]
    if bad:
        sys.exit(f"ERROR: invalid labels for {sorted(set(bad))}")
    write_csv(CLAIM_LABELS, LABEL_FIELDS,
              [{"claim_id": i, "llm_label": got[i]["label"], "llm_reason": got[i]["reason"],
                "human_label": "", "notes": ""} for i in ids])
    cov = read_jsonl(os.path.join(folder, "out", "coverage.jsonl"))
    questions = question_types()
    expected = sorted({c["question_id"] for c in claims
                       if questions[c["question_id"]]["type"] == "partial"})
    if sorted(r["question_id"] for r in cov) != expected \
            or any(r["states_missing"] not in ("yes", "no") for r in cov):
        sys.exit("ERROR: judge output for the yes/no items is incomplete or invalid")
    write_csv(COVERAGE, COVERAGE_FIELDS,
              [{"question_id": r["question_id"], "llm_states_missing": r["states_missing"],
                "llm_reason": r["reason"], "human_states_missing": "", "notes": ""}
               for r in sorted(cov, key=lambda r: r["question_id"])])
    print(f"imported {len(ids)} claim labels and {len(cov)} yes/no labels")


def sample():
    claims = read_jsonl(f"{DIR}/claims.jsonl")
    llm = {r["claim_id"]: r["llm_label"] for r in read_csv(CLAIM_LABELS, LABEL_FIELDS)}
    qtype = {q: r["type"] for q, r in question_types().items()}
    picked = draw_sample(claims, llm, qtype)
    write_csv(SAMPLE, ["review_order", "claim_id"],
              [{"review_order": i, "claim_id": c} for i, c in enumerate(picked, 1)])
    by_claim = {c["claim_id"]: c for c in claims}
    print(f"{len(picked)} claims -> {SAMPLE}")
    for t in sorted(set(qtype[c["question_id"]] for c in claims)):
        mine = [by_claim[i] for i in picked if qtype[by_claim[i]["question_id"]] == t]
        print(f"  {t}: {len(mine)} claims from "
              f"{len({c['question_id'] for c in mine})} questions")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["export", "import", "sample"])
    p.add_argument("folder", nargs="?")
    args = p.parse_args()
    if args.step != "sample" and not args.folder:
        p.error(f"{args.step} needs a folder")
    folder = os.path.abspath(args.folder) if args.folder else None
    os.chdir(ROOT)
    if args.step == "export":
        export(folder)
    elif args.step == "import":
        import_labels(folder)
    else:
        sample()


if __name__ == "__main__":
    main()
