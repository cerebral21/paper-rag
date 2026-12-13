"""Fill final_label and label_source after adjudication. No LLM calls.

    python scripts/finalize_labels.py

Run after `python scripts/review.py --adjudicate` is finished. For every row of
eval/labels.csv:

    sample pair, blind label != LLM label   keeps the adjudicated final_label  (human)
    sample pair, blind label == LLM label   final_label = human_label          (human)
    pair outside the sample                 final_label = llm_label            (llm)

llm_label, llm_reason, human_label and notes are never changed. It refuses to
write anything if the pre-registered agreement threshold was not met, if
eval/results/agreement.json no longer matches the blind labels, if the blind
pass or the adjudication is unfinished, or if an existing final_label
contradicts the rules above. Rerunning it changes nothing.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from review import LabelStore  # noqa: E402

from src.metrics import binary_kappa  # noqa: E402

GRADES = ("0", "1", "2")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", default="eval/human_sample.csv")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--agreement", default="eval/results/agreement.json")
    return p.parse_args()


def fill_final_labels(rows, sample_keys, agreement):
    """Set final_label and label_source on `rows` (dicts from labels.csv).

    Raises ValueError, before changing any row, if something is not ready.
    Returns {"human": n, "llm": n, "adjudicated": n}.
    """
    if not agreement.get("threshold_met"):
        raise ValueError("agreement threshold not met; LLM labels must not be used")
    index = {(r["question_id"], r["chunk_id"]): r for r in rows}
    sample = set(sample_keys)
    if sample - set(index):
        raise ValueError("some sample pairs are missing from the labels file")
    ordered = sorted(sample)
    unlabelled = sum(index[k]["human_label"] not in GRADES for k in ordered)
    if unlabelled:
        raise ValueError(f"blind pass not finished: {unlabelled} sample pairs have no human_label")
    kappa = binary_kappa([int(index[k]["human_label"]) for k in ordered],
                         [int(index[k]["llm_label"]) for k in ordered])
    recorded = agreement["binary_kappa_lenient"]
    if len(sample) != agreement["n"] or kappa is None or abs(kappa - recorded) > 1e-9:
        raise ValueError("agreement.json does not match the current blind labels; "
                         "the labels changed after the agreement was measured")

    plan, pending, counts = [], 0, {"human": 0, "llm": 0, "adjudicated": 0}
    for key, row in index.items():
        final = row["final_label"]
        if key in sample:
            source = "human"
            if row["human_label"] != row["llm_label"]:
                if final not in GRADES:
                    pending += 1
                    continue
                value = final
                counts["adjudicated"] += 1
            else:
                value = row["human_label"]
        else:
            if row["human_label"]:
                raise ValueError(f"{key} has a human_label but is not in the sample")
            source, value = "llm", row["llm_label"]
        if value not in GRADES:
            raise ValueError(f"{key} has no usable label ({value!r})")
        if final and final != value:
            raise ValueError(f"{key} already has final_label {final}, expected {value}")
        counts[source] += 1
        plan.append((row, value, source))
    if pending:
        raise ValueError(f"adjudication not finished: {pending} disagreements have no final_label "
                         f"(run python scripts/review.py --adjudicate)")
    for row, value, source in plan:
        row["final_label"], row["label_source"] = value, source
    return counts


def main():
    args = parse_args()
    os.chdir(ROOT)
    with open(args.sample, encoding="utf-8", newline="") as f:
        sample = [(r["question_id"], r["chunk_id"]) for r in csv.DictReader(f)]
    if not os.path.exists(args.agreement):
        sys.exit(f"ERROR: {args.agreement} not found. Run scripts/agreement.py first.")
    with open(args.agreement, encoding="utf-8") as f:
        agreement = json.load(f)
    store = LabelStore(args.labels)
    try:
        counts = fill_final_labels(store.rows, sample, agreement)
    except ValueError as e:
        sys.exit(f"ERROR: {e}. Nothing was written.")
    store.save()
    print(f"final_label filled for {len(store.rows)} pairs in {args.labels}: "
          f"{counts['human']} human ({counts['adjudicated']} of them adjudicated), "
          f"{counts['llm']} llm")


if __name__ == "__main__":
    main()
