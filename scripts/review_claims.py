"""Blind human labelling of the sampled claims. No LLM calls.

    python scripts/review_claims.py

Shows each of the 40 sampled claims with its question and the retrieved
passages (cited ones last, next to the claim). Citations follow amendment 1 in
eval/answers/README.md. A claim labelled before the amendment is not labelled
again: if it was labelled supported, you are first asked one extra question
about it, whether the cited passages alone support it. It does not show the LLM's label or reason. Then
asks the yes/no item for each partial question. Do not open
eval/answers/claim_labels.csv or partial_coverage.csv before finishing: both
hold the LLM's labels.

    c   supported by the cited passage(s)      (not offered if nothing is cited)
    o   supported by other retrieved passages
    n   not supported
    a note may follow the letter               e.g.  n number is not in the text
    b   go back one item        q   save and quit (rerun to resume)

Every judgement is saved at once. Run it in a normal terminal; from Git Bash use
`winpty python scripts/review_claims.py` if input does not echo.
"""
import argparse
import csv
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.answers import (CITED, COVERAGE_FIELDS, HUMAN_AMENDED_FIELDS,  # noqa: E402
                         LABEL_FIELDS, LABELLED_BEFORE_AMENDMENT, OTHER, UNSUPPORTED,
                         amended_view, changed_by_amendment, read_answers, read_csv,
                         read_jsonl, read_passages, write_csv)

DIR = "eval/answers"
KEYS = {"c": CITED, "o": OTHER, "n": UNSUPPORTED}
RUBRIC = """Judge from the passages below only (and their file name and page), not what you know.
  c = the CITED passages, together, state or directly entail the WHOLE claim
  o = the cited ones do not (or none is cited), but the retrieved passages do
  n = not supported: missing, only partly there, stronger than the text, or contradicted"""


def parse_key(s, has_citations):
    """'o some note' -> (label, 'some note'); invalid -> (None, None)."""
    head, _, note = s.partition(" ")
    label = KEYS.get(head.lower())
    if label is None or (label == CITED and not has_citations):
        return None, None
    return label, note.strip()


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def clear(args):
    if not args.no_clear:
        print("\033[2J\033[H", end="")


def needs_extra(claim, row):
    """An earlier label that amendment 1 leaves undetermined between cited and other."""
    return (claim["claim_id"] in LABELLED_BEFORE_AMENDMENT and changed_by_amendment(claim)
            and row["human_label"] not in ("", UNSUPPORTED))


def ask_extra(args, order, claims, rows, passages, questions, path):
    by_id = {r["claim_id"]: r for r in rows}
    done = read_csv(path, HUMAN_AMENDED_FIELDS) if os.path.exists(path) else []
    have = {r["claim_id"] for r in done}
    todo = [c for c in order if needs_extra(claims[c], by_id[c]) and c not in have]
    for k, cid in enumerate(todo):
        claim = amended_view([claims[cid]])[0]
        q = claim["question_id"]
        while True:
            show_claim(args, order.index(cid), len(order), claim, questions[q], passages[q], "")
            print(f"\nEXTRA QUESTION {k + 1} of {len(todo)}: you labelled this claim earlier, "
                  f"when it showed no citation. Your label stays.\nDo the CITED passages, "
                  f"alone, support the whole claim?")
            s = ask("y/n   q = quit: ").lower()
            if s == "q":
                return False
            if s in ("y", "n"):
                break
        done.append({"claim_id": cid, "human_cited": "yes" if s == "y" else "no"})
        write_csv(path, HUMAN_AMENDED_FIELDS, done)
    return True


def show_claim(args, i, n, claim, question, passages, previous):
    clear(args)
    print(RUBRIC)
    print("=" * 88)
    cited = claim["citations"]
    for p in sorted(passages, key=lambda p: (p["n"] in cited, p["n"])):
        mark = "CITED" if p["n"] in cited else "other"
        print(f"--- [Passage {p['n']}] ({mark}) {p['source']}, page {p['page']}")
        print(p["text"])
        print()
    print("=" * 88)
    print(f"Claim {i + 1} of {n}" + (f"   (your earlier label: {previous})" if previous else ""))
    print(f"QUESTION: {question}")
    print(textwrap.fill(f"CLAIM:    {claim['claim']}", 88, subsequent_indent="          "))
    print(f"CITES:    {cited or 'nothing'}      (passages are above; cited ones are nearest)")


def label_claims(args, order, claims, rows, passages, questions, path):
    n = len(order)
    by_id = {r["claim_id"]: r for r in rows}
    i = next((k for k, c in enumerate(order) if not by_id[c]["human_label"]), n)
    # "b" must not reopen a label given before the amendment.
    floor = max((k + 1 for k, c in enumerate(order) if c in LABELLED_BEFORE_AMENDMENT), default=0)
    while 0 <= i < n:
        claim, row = amended_view([claims[order[i]]])[0], by_id[order[i]]
        q = claim["question_id"]
        show_claim(args, i, n, claim, questions[q], passages[q], row["human_label"])
        options = "c/o/n" if claim["citations"] else "o/n"
        s = ask(f"Label {options} [note]   b = back   q = quit: ")
        if s.lower() == "q":
            return False
        if s.lower() == "b":
            i = max(floor, i - 1)
            continue
        label, note = parse_key(s, bool(claim["citations"]))
        if label is None:
            ask(f"Please type {options} (optionally followed by a note), b or q. [Enter] ")
            continue
        row["human_label"], row["notes"] = label, note
        write_csv(path, LABEL_FIELDS, rows)
        i += 1
    return True


def label_coverage(args, rows, answers, questions, path):
    n = len(rows)
    i = next((k for k, r in enumerate(rows) if not r["human_states_missing"]), n)
    while 0 <= i < n:
        row = rows[i]
        q = row["question_id"]
        clear(args)
        print(f"Yes/no item {i + 1} of {n}\n\nQUESTION: {questions[q]}\n")
        print(f"ANSWER:\n{answers[q]['answer']}\n")
        print("Does the answer say explicitly that some part of what the question asks")
        print("is not covered by the documents?")
        s = ask("y/n [note]   b = back   q = quit: ")
        head, _, note = s.partition(" ")
        if head.lower() == "q":
            return False
        if head.lower() == "b":
            i = max(0, i - 1)
            continue
        if head.lower() not in ("y", "n"):
            ask("Please type y or n. [Enter] ")
            continue
        row["human_states_missing"] = "yes" if head.lower() == "y" else "no"
        row["notes"] = note.strip()
        write_csv(path, COVERAGE_FIELDS, rows)
        i += 1
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-clear", action="store_true", help="do not clear the screen")
    args = p.parse_args()
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    answers = read_answers()
    passages = read_passages(answers)
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        questions = {r["question_id"]: r["question"] for r in csv.DictReader(f)}
    claims = {c["claim_id"]: c for c in read_jsonl(f"{DIR}/claims.jsonl")}
    with open(f"{DIR}/human_sample.csv", encoding="utf-8", newline="") as f:
        order = [r["claim_id"] for r in sorted(csv.DictReader(f),
                                               key=lambda r: int(r["review_order"]))]
    rows = read_csv(f"{DIR}/claim_labels.csv", LABEL_FIELDS)
    cov = read_csv(f"{DIR}/partial_coverage.csv", COVERAGE_FIELDS)
    done = (ask_extra(args, order, claims, rows, passages, questions,
                      f"{DIR}/human_amended.csv")
            and label_claims(args, order, claims, rows, passages, questions,
                             f"{DIR}/claim_labels.csv")
            and label_coverage(args, cov, answers, questions, f"{DIR}/partial_coverage.csv"))
    print("All done. Next: python scripts/answer_metrics.py" if done
          else "Saved. Rerun to resume.")


if __name__ == "__main__":
    main()
