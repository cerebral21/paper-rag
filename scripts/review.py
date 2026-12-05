"""Human relevance review: blind pass, then adjudication. No LLM calls.

Blind pass (do this first):
    python scripts/review.py

    Shows the rubric, the question and the full passage for each pair of
    eval/human_sample.csv, in its shuffled review order. It does NOT show the
    LLM label or reason, the question type, the stratum, or which runs
    retrieved the pair. Do not open eval/human_sample.csv or eval/labels.csv
    before the blind pass is finished: both reveal the LLM label.

    Input:  0, 1 or 2, optionally followed by a note    e.g.  1 only defines the term
            b   go back one item (to fix a mistake)
            q   save and quit (rerun to resume where you stopped)
    Every judgement is saved immediately to eval/labels.csv:
    human_label, label_source=human, notes="blind: <note>". llm_label and
    llm_reason are never changed.

Adjudication pass (only after scripts/agreement.py has been run):
    python scripts/review.py --adjudicate

    Shows only the sample pairs where your blind label differs from the LLM's,
    with both labels and the LLM's reason. Your decision goes into final_label
    (label_source=human). human_label keeps your blind label, so the
    pre-adjudication agreement stays reproducible.

Run it in a normal terminal (PowerShell, cmd or the VS Code terminal). From
Git Bash, use `winpty python scripts/review.py` if input does not echo.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUBRIC = """RUBRIC  (judge the passage text alone, not your knowledge of the paper)
  2 = directly answers the question, or contains a key part of the answer
  1 = on topic and partly useful, but does not answer the question on its own
  0 = not relevant, or relevant only by sharing keywords"""

FIELDS = ["question_id", "chunk_id", "llm_label", "llm_reason", "human_label",
          "final_label", "label_source", "notes"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adjudicate", action="store_true")
    p.add_argument("--sample", default="eval/human_sample.csv")
    p.add_argument("--labels", default="eval/labels.csv")
    p.add_argument("--pool", default="eval/pool.jsonl")
    p.add_argument("--agreement", default="eval/results/agreement.json",
                   help="must exist before --adjudicate (stats come first)")
    p.add_argument("--no-clear", action="store_true", help="do not clear the screen")
    return p.parse_args()


class LabelStore:
    """eval/labels.csv in memory; every save rewrites it atomically."""

    def __init__(self, path):
        self.path = path
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                sys.exit(f"ERROR: unexpected columns in {path}: {reader.fieldnames}")
            self.rows = list(reader)
        self.index = {(r["question_id"], r["chunk_id"]): r for r in self.rows}
        self._llm_snapshot = [(r["llm_label"], r["llm_reason"]) for r in self.rows]

    def save(self):
        if [(r["llm_label"], r["llm_reason"]) for r in self.rows] != self._llm_snapshot:
            sys.exit("ERROR: llm_label/llm_reason changed in memory; refusing to save")
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)


def set_note(row, kind, note):
    """notes holds 'blind: ...' and 'adjudication: ...' parts, separated by ' | '."""
    parts = [p for p in row["notes"].split(" | ") if p and not p.startswith(kind + ":")]
    if note:
        parts.append(f"{kind}: {note}")
    order = {"blind": 0, "adjudication": 1}
    parts.sort(key=lambda p: order.get(p.split(":")[0], 2))
    row["notes"] = " | ".join(parts)


def clear(args):
    if not args.no_clear:
        print("\033[2J\033[H", end="")


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def parse_judgement(s):
    """'1 some note' -> (1, 'some note'); invalid -> (None, None)."""
    head, _, note = s.partition(" ")
    if head in ("0", "1", "2"):
        return int(head), note.strip().replace("\n", " ")
    return None, None


def show(args, i, n, item, extra="", what="Item"):
    clear(args)
    print(RUBRIC)
    print("=" * 78)
    print(f"{what} {i + 1} of {n}{extra}")
    print("=" * 78)
    print(f"QUESTION:\n{item['question']}\n")
    print(f"PASSAGE:\n{item['text']}")
    print("-" * 78)


def blind_pass(args, sample, store, pool):
    n = len(sample)
    i = next((k for k, s in enumerate(sample)
              if store.index[s].get("human_label", "") == ""), n)
    if i == n:
        print(f"All {n} sample pairs already have a human label. Blind pass complete.")
        return
    if i > 0:
        print(f"Resuming at item {i + 1} of {n}.")
    while 0 <= i < n:
        key = sample[i]
        row = store.index[key]
        prev = row["human_label"]
        show(args, i, n, pool[key],
             f"   (your earlier label: {prev})" if prev != "" else "")
        s = ask("Label 0/1/2 [note]   b = back   q = quit: ")
        if s.lower() == "q":
            print(f"Saved. {sum(store.index[k]['human_label'] != '' for k in sample)} of {n} "
                  f"labelled. Rerun to resume.")
            return
        if s.lower() == "b":
            i = max(0, i - 1)
            continue
        label, note = parse_judgement(s)
        if label is None:
            input("Please type 0, 1 or 2 (optionally followed by a note), b or q. [Enter] ")
            continue
        row["human_label"] = str(label)
        row["label_source"] = "human"
        set_note(row, "blind", note)
        store.save()
        i += 1
    print(f"Blind pass complete: all {n} pairs labelled and saved to {args.labels}.")
    print("Next: python scripts/agreement.py   (then: python scripts/review.py --adjudicate)")


def adjudication_pass(args, sample, store, pool):
    if not os.path.exists(args.agreement):
        sys.exit(f"ERROR: run scripts/agreement.py first ({args.agreement} not found). "
                 f"Agreement is measured before adjudication.")
    missing = [k for k in sample if store.index[k]["human_label"] == ""]
    if missing:
        sys.exit(f"ERROR: blind pass not finished ({len(missing)} pairs unlabelled)")
    todo = [k for k in sample
            if store.index[k]["human_label"] != store.index[k]["llm_label"]]
    n = len(todo)
    if n == 0:
        print("No disagreements to adjudicate.")
        return
    i = next((k for k, key in enumerate(todo) if store.index[key]["final_label"] == ""), n)
    if i == n:
        print(f"All {n} disagreements already adjudicated.")
        return
    while 0 <= i < n:
        key = todo[i]
        row = store.index[key]
        extra = f"   (your earlier decision: {row['final_label']})" if row["final_label"] else ""
        show(args, i, n, pool[key], extra, what="Disagreement")
        print(f"YOUR BLIND LABEL: {row['human_label']}")
        print(f"LLM LABEL:        {row['llm_label']}   reason: {row['llm_reason']}")
        print("-" * 78)
        s = ask("Final label 0/1/2 [note]   b = back   q = quit: ")
        if s.lower() == "q":
            print("Saved. Rerun with --adjudicate to resume.")
            return
        if s.lower() == "b":
            i = max(0, i - 1)
            continue
        label, note = parse_judgement(s)
        if label is None:
            input("Please type 0, 1 or 2 (optionally followed by a note), b or q. [Enter] ")
            continue
        row["final_label"] = str(label)
        row["label_source"] = "human"
        set_note(row, "adjudication", note)
        store.save()
        i += 1
    print(f"Adjudication complete: {n} disagreements decided, saved to {args.labels}.")


def main():
    args = parse_args()
    os.chdir(ROOT)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(args.sample, encoding="utf-8", newline="") as f:
        sample = [(r["question_id"], r["chunk_id"])
                  for r in sorted(csv.DictReader(f), key=lambda r: int(r["review_order"]))]
    pool = {}
    with open(args.pool, encoding="utf-8") as f:
        for ln in f:
            p = json.loads(ln)
            pool[(p["question_id"], p["chunk_id"])] = {"question": p["question"], "text": p["text"]}
    store = LabelStore(args.labels)
    for key in sample:
        if key not in store.index or key not in pool:
            sys.exit(f"ERROR: sample pair {key} is missing from {args.labels} or {args.pool}")
    if args.adjudicate:
        adjudication_pass(args, sample, store, pool)
    else:
        blind_pass(args, sample, store, pool)


if __name__ == "__main__":
    main()
