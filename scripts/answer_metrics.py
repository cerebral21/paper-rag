"""Agreement and answer-level metrics, as pre-registered in eval/answers/README.md. No LLM.

    python scripts/answer_metrics.py      # after python scripts/review_claims.py

Refuses to compute anything until the human labels are complete. If the binary
kappa (supported vs not_supported) is below 0.70 it writes the agreement
statistics only and exits with status 2. Writes eval/answers/results.md.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from agreement import stratified_agresti_coull  # noqa: E402

from src.answers import (CITED, COVERAGE_FIELDS, HUMAN_AMENDED_FIELDS,  # noqa: E402
                         LABEL_FIELDS, LABELLED_BEFORE_AMENDMENT, LABELS, LLM_AMENDED_FIELDS,
                         TYPES, UNSUPPORTED, amended_view, changed_by_amendment, claim_metrics,
                         fully_grounded, human_under_both, llm_amended, read_answers, read_csv,
                         read_jsonl)
from src.metrics import (cohen_kappa, confusion_matrix, is_abstention,  # noqa: E402
                         raw_agreement)

DIR = "eval/answers"
THRESHOLD = 0.70


def agreement(human, llm):
    """Statistics for paired lists of claim labels."""
    supported = ([x != UNSUPPORTED for x in human], [x != UNSUPPORTED for x in llm])
    cited = ([x == CITED for x in human], [x == CITED for x in llm])
    out = {"n": len(human), "raw_3class": raw_agreement(human, llm),
           "confusion": confusion_matrix(human, llm, classes=LABELS)}
    for name, (a, b) in (("supported", supported), ("cited", cited)):
        a, b = [int(x) for x in a], [int(x) for x in b]
        out[f"raw_{name}"] = raw_agreement(a, b)
        out[f"kappa_{name}"] = cohen_kappa(a, b, classes=(0, 1))
    return out


def passes(kappa):
    return kappa is not None and kappa >= THRESHOLD


def final_labels(rows, sample):
    """(claim_id -> label, claim_id -> 'human'|'llm'): the owner's label inside
    the sample, the LLM's outside it."""
    labels, source = {}, {}
    for r in rows:
        mine = r["claim_id"] in sample
        if mine and r["human_label"] not in LABELS:
            raise ValueError(f"{r['claim_id']}: no human label yet")
        if not mine and r["human_label"]:
            raise ValueError(f"{r['claim_id']}: human label on a claim outside the sample")
        labels[r["claim_id"]] = r["human_label"] if mine else r["llm_label"]
        source[r["claim_id"]] = "human" if mine else "llm"
    return labels, source


def both_rules(claims, rows, sample, llm_cited, extra):
    """{"registered": rows, "amended": rows}: the label rows under each citation rule."""
    by_id = {c["claim_id"]: c for c in claims}
    out = {"registered": [], "amended": []}
    for r in rows:
        claim = by_id[r["claim_id"]]
        human = ("", "")
        if r["claim_id"] in sample:
            if r["human_label"] not in LABELS:
                raise ValueError(f"{r['claim_id']}: no human label yet")
            before = r["claim_id"] in LABELLED_BEFORE_AMENDMENT
            if (before and changed_by_amendment(claim) and r["human_label"] != UNSUPPORTED
                    and r["claim_id"] not in extra):
                raise ValueError(f"{r['claim_id']}: the extra question is not answered")
            human = human_under_both(claim, r["human_label"], before, extra)
        elif r["human_label"]:
            raise ValueError(f"{r['claim_id']}: human label on a claim outside the sample")
        out["registered"].append({**r, "human_label": human[0]})
        out["amended"].append({**r, "human_label": human[1],
                               "llm_label": llm_amended(claim, r["llm_label"], llm_cited)})
    return out


def flip_estimate(rows, sample, qtype_of):
    """Estimated LLM labels (over all claims) that would flip supported <-> not."""
    strata = {}
    for r in rows:
        key = (qtype_of[r["claim_id"]], r["llm_label"])
        s = strata.setdefault(key, {"pool_size": 0, "pairs": []})
        s["pool_size"] += 1
        if r["claim_id"] in sample:
            s["pairs"].append(r)

    def flipped(r):
        return (r["llm_label"] == UNSUPPORTED) != (r["human_label"] == UNSUPPORTED)

    if any(not s["pairs"] for s in strata.values()):
        return None     # a stratum with no sampled claim cannot be estimated
    return stratified_agresti_coull(strata, flipped)


def fmt(x):
    return "undefined" if x is None else f"{x:.3f}"


def load_amendment():
    llm = {r["claim_id"]: r["llm_cited"]
           for r in read_csv(f"{DIR}/llm_amended.csv", LLM_AMENDED_FIELDS)}
    path = f"{DIR}/human_amended.csv"
    extra = ({r["claim_id"]: r["human_cited"] for r in read_csv(path, HUMAN_AMENDED_FIELDS)}
             if os.path.exists(path) else {})
    return llm, extra


def main():
    os.chdir(ROOT)
    claims = read_jsonl(f"{DIR}/claims.jsonl")
    rows = read_csv(f"{DIR}/claim_labels.csv", LABEL_FIELDS)
    cov = read_csv(f"{DIR}/partial_coverage.csv", COVERAGE_FIELDS)
    with open(f"{DIR}/human_sample.csv", encoding="utf-8", newline="") as f:
        sample = {r["claim_id"] for r in csv.DictReader(f)}
    with open("eval/questions.csv", encoding="utf-8", newline="") as f:
        qtype = {r["question_id"]: r["type"] for r in csv.DictReader(f)}
    if any(not r["human_states_missing"] for r in cov):
        sys.exit("ERROR: the yes/no items are not all labelled: run scripts/review_claims.py")
    llm_cited, extra = load_amendment()
    try:
        rules = both_rules(claims, rows, sample, llm_cited, extra)
    except ValueError as e:
        sys.exit(f"ERROR: {e}. Run scripts/review_claims.py")

    stats, finals = {}, {}
    for rule, rule_rows in rules.items():
        in_sample = [r for r in rule_rows if r["claim_id"] in sample]
        stats[rule] = agreement([r["human_label"] for r in in_sample],
                                [r["llm_label"] for r in in_sample])
        finals[rule] = final_labels(rule_rows, sample)
    a = stats["amended"]       # supported vs not is the same under both rules
    yes_no = sum(r["human_states_missing"] == r["llm_states_missing"] for r in cov)
    flips = flip_estimate(rules["registered"], sample,
                          {c["claim_id"]: qtype[c["question_id"]] for c in claims})

    L = ["# Answer-level evaluation of results_25_final/ (development set)", "",
         "Generated by `python scripts/answer_metrics.py`. Definitions, pre-registered, and "
         "amendment 1 (a citation marker also covers earlier sentences of its paragraph, "
         "approved before any metric was computed): [README.md](README.md). The metrics say "
         "whether claims are backed by the passages the model was given, not whether an "
         "answer is correct or complete.", "",
         "## Agreement between the owner (blind) and the LLM judge", "",
         f"{a['n']} claims, stratified sample. Only the first row is a pre-registered gate.", "",
         "| comparison | raw agreement | Cohen's kappa | role |", "|---|---|---|---|",
         f"| supported vs not supported | {a['raw_supported']:.3f} | "
         f"{fmt(a['kappa_supported'])} | gate, threshold {THRESHOLD:.2f} |"]
    for rule, x in stats.items():
        L.append(f"| supported by cited vs the rest, {rule} rule | {x['raw_cited']:.3f} | "
                 f"{fmt(x['kappa_cited'])} | secondary |")
    L += [f"| all three labels, amended rule | {a['raw_3class']:.3f} | – | secondary |", "",
          "Confusion matrix, amended rule (rows = owner, columns = LLM):", "",
          "| | " + " | ".join(LABELS) + " |", "|---|---|---|---|"]
    L += [f"| {lab} | " + " | ".join(str(n) for n in row) + " |"
          for lab, row in zip(LABELS, a["confusion"])]
    L += ["", f"Yes/no items (states what is missing): {yes_no} of {len(cov)} agree."]
    if flips:
        L.append(f"\nEstimated LLM labels that would flip between supported and not supported "
                 f"under human review: {flips[0]:.1f} of {len(rows)} "
                 f"(95% interval {flips[1]:.1f} to {flips[2]:.1f}).")

    ok = passes(a["kappa_supported"])
    if not ok:
        L += ["", f"**Threshold not met** (kappa {fmt(a['kappa_supported'])} < {THRESHOLD:.2f}). "
              "No metric is computed from the LLM labels."]
    else:
        L += metric_sections(claims, finals, qtype, cov, stats)
    with open(f"{DIR}/results.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if ok else 2)


def metric_sections(claims, finals, qtype, cov, agree):
    views = {"registered": claims, "amended": amended_view(claims)}
    titles = {"registered": "Citations: registered rule (a marker covers its own sentence)",
              "amended": "Citations: amendment 1 (a marker covers back to the previous marker)"}
    labels, source = finals["amended"]
    n_human = sum(s == "human" for s in source.values())

    def groups(view):
        out = [(t, [c for c in view if qtype[c["question_id"]] == t]) for t in TYPES]
        return out + [("both", view)]

    head = ["| | " + " | ".join([*TYPES, "both"]) + " |", "|---|" + "---|" * (len(TYPES) + 1)]
    L = ["", "## Claim support (the same under both citation rules)", "",
         f"Human-validated (the gate above). Final labels: {n_human} from the owner, "
         f"{len(source) - n_human} from the LLM.", "", *head,
         "| claims | " + " | ".join(str(len(g)) for _, g in groups(claims)) + " |",
         "| claim support rate | "
         + " | ".join(fmt(claim_metrics(g, labels)["claim_support_rate"])
                      for _, g in groups(claims)) + " |"]
    for rule, view in views.items():
        lab = finals[rule][0]
        status = ("human-validated on the secondary kappa"
                  if passes(agree[rule]["kappa_cited"]) else "LLM-judged, **not validated**")
        L += ["", f"## {titles[rule]}", "",
              f"Citation precision and fully grounded answers: {status}.", "", *head]
        for key, name in (("citation_precision", "citation precision"),
                          ("uncited_claim_rate", "uncited-claim rate")):
            L.append(f"| {name} | " + " | ".join(fmt(claim_metrics(g, lab)[key])
                                                 for _, g in groups(view)) + " |")
        grounded = [fully_grounded(g, lab) for _, g in groups(view)]
        L.append("| fully grounded answers | "
                 + " | ".join(f"{len(q)} of {n}" for q, n in grounded) + " |")
    answers = read_answers()
    abst = {q: is_abstention(answers[q]["answer"]) for q in answers}
    na = [q for q in abst if qtype[q] == "not_answerable"]
    other = [q for q in abst if qtype[q] != "not_answerable"]
    stated = sum(r["human_states_missing"] == "yes" for r in cov)
    L += ["", "## Abstention and partial coverage", "",
          f"- Correct abstention: {sum(abst[q] for q in na)} of {len(na)} not-answerable "
          f"questions.",
          f"- Abstention on answerable or partial questions: {sum(abst[q] for q in other)} of "
          f"{len(other)}.",
          f"- Partial questions whose answer states what is missing: {stated} of {len(cov)} "
          f"(owner's labels).",
          "", "## Claims not supported by any retrieved passage", ""]
    L += [f"- `{c['claim_id']}` ({source[c['claim_id']]} label): {c['claim']}"
          for c in claims if labels[c["claim_id"]] == UNSUPPORTED] or ["None."]
    return L


if __name__ == "__main__":
    main()
