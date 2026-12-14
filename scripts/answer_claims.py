"""Turn the hand segmentation of the committed answers into claim records. No LLM.

    python scripts/answer_claims.py

Reads results_25_final/ and eval/answers/segments.jsonl, checks that every
sentence of every non-abstaining answer is accounted for, takes each claim's
citations from its sentence, and writes eval/answers/claims.jsonl.
"""
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.answers import build_claims, read_answers, read_jsonl  # noqa: E402


def main():
    os.chdir(ROOT)
    claims = build_claims(read_answers(), read_jsonl("eval/answers/segments.jsonl"))
    with open("eval/answers/claims.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        qtype = {r["question_id"]: r["type"] for r in csv.DictReader(f)}
    by_type = Counter(qtype[c["question_id"]] for c in claims)
    answers = Counter(qtype[q] for q in {c["question_id"] for c in claims})
    print(f"{len(claims)} claims -> eval/answers/claims.jsonl")
    for t, n in sorted(by_type.items()):
        uncited = sum(not c["citations"] for c in claims if qtype[c["question_id"]] == t)
        print(f"  {t}: {n} claims from {answers[t]} answers, {uncited} without a citation")


if __name__ == "__main__":
    main()
