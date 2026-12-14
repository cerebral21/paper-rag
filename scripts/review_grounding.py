"""Blind human labelling of the Phase 5 sample. No LLM calls.

    python scripts/review_grounding.py

Shows each sampled claim with its question and the retrieved passages (cited
ones last, next to the claim). It shows no variant, no LLM label and no whole
answer. Do not open anything else in eval/grounding/ or results_phase5/ before
finishing: claim_labels.csv and coverage.csv hold the LLM's labels, and the
other files tell which prompt wrote a claim.

    c   supported by the cited passage(s)      (not offered if nothing is cited)
    o   supported by other retrieved passages
    n   not supported
    a note may follow the letter               e.g.  n number is not in the text
    b   go back one item        q   save and quit (rerun to resume)

Every judgement is saved at once. Run it in a normal terminal; from Git Bash use
`winpty python scripts/review_grounding.py` if input does not echo.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from review_claims import label_claims  # noqa: E402

from src.answers import (LABEL_FIELDS, read_answers, read_csv, read_jsonl,  # noqa: E402
                         read_passages)

DIR = "eval/grounding"


def load_claims(units):
    """The units in the shape review_claims shows claims in."""
    return {u["unit_id"]: {"claim_id": u["unit_id"], "question_id": u["question_id"],
                           "claim": u["claim"], "citations": u["citations"],
                           "citations_amended": u["citations"]} for u in units}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-clear", action="store_true", help="do not clear the screen")
    args = p.parse_args()
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    passages = read_passages(read_answers())
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        questions = {r["question_id"]: r["question"] for r in csv.DictReader(f)}
    claims = load_claims(read_jsonl(f"{DIR}/units.jsonl"))
    with open(f"{DIR}/human_sample.csv", encoding="utf-8", newline="") as f:
        order = [r["claim_id"] for r in sorted(csv.DictReader(f),
                                               key=lambda r: int(r["review_order"]))]
    path = f"{DIR}/claim_labels.csv"
    done = label_claims(args, order, claims, read_csv(path, LABEL_FIELDS), passages,
                        questions, path)
    print("All done. Tell Claude you are done." if done else "Saved. Rerun to resume.")


if __name__ == "__main__":
    main()
