"""Phase 5 agreement, metrics, guardrails and decision, as registered in
eval/grounding/README.md. No LLM.

    python scripts/grounding_metrics.py      # after python scripts/review_grounding.py

Refuses to compute anything until the human labels are complete. If the binary
kappa (supported vs not_supported) is below 0.70 it writes the agreement
statistics only and exits with status 2. Writes eval/grounding/results.md.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from answer_metrics import THRESHOLD, agreement, final_labels, fmt, passes  # noqa: E402

from src.answers import LABEL_FIELDS, LABELS, read_csv, read_jsonl  # noqa: E402
from src.grounding import (SCORED_TYPES, TREATMENTS, VARIANTS, decide,  # noqa: E402
                           guardrails, paired, question_outcomes, read_variants, summarise,
                           variant_claims)
from src.metrics import is_abstention  # noqa: E402

DIR = "eval/grounding"
FALSE_PREMISE = "q22"


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total_costs(rows):
    return {v: sum(float(r["cost_usd"]) for r in rows if r["variant"] == v) for v in VARIANTS}


def variant_tables(membership, claims, unit_labels, coverage, answers, qtype):
    """({variant: summary}, {variant: question outcomes}, {variant: claims}, labels)."""
    labels = {c["claim_id"]: unit_labels[c["unit_id"]] for c in claims}
    summaries, outcomes, by_variant = {}, {}, {}
    for v in VARIANTS:
        mine = variant_claims(v, membership, claims)
        item = {m["question_id"]: m["item_id"] for m in membership if m["variant"] == v}
        abstained = {q: is_abstention(a["answer"]) for q, a in answers[v].items()}
        stated = {q: coverage.get(item[q], "no") == "yes" for q in item}
        summaries[v] = summarise(mine, labels, abstained, qtype, stated)
        outcomes[v] = question_outcomes(mine, labels)
        by_variant[v] = mine
    return summaries, outcomes, by_variant, labels


def agreement_section(rows, sample, by_variant):
    in_sample = [r for r in rows if r["claim_id"] in sample]
    a = agreement([r["human_label"] for r in in_sample], [r["llm_label"] for r in in_sample])
    L = ["## Agreement between the owner (blind) and the LLM judge", "",
         f"{a['n']} claim units. Only the first row is a gate.", "",
         "| comparison | raw agreement | Cohen's kappa | role |", "|---|---|---|---|",
         f"| supported vs not supported | {a['raw_supported']:.3f} | "
         f"{fmt(a['kappa_supported'])} | gate, threshold {THRESHOLD:.2f} |",
         f"| supported by cited vs the rest | {a['raw_cited']:.3f} | {fmt(a['kappa_cited'])} "
         f"| secondary |",
         f"| all three labels | {a['raw_3class']:.3f} | – | secondary |", "",
         "Confusion matrix (rows = owner, columns = LLM):", "",
         "| | " + " | ".join(LABELS) + " |", "|---|---|---|---|"]
    L += [f"| {lab} | " + " | ".join(str(n) for n in row) + " |"
          for lab, row in zip(LABELS, a["confusion"])]
    by_id = {r["claim_id"]: r for r in in_sample}
    parts = []
    for v in VARIANTS:
        mine = sorted({c["unit_id"] for c in by_variant[v]} & set(by_id))
        same = sum(by_id[u]["human_label"] == by_id[u]["llm_label"] for u in mine)
        parts.append(f"{v.upper()} {same} of {len(mine)}")
    L += ["", "Same three-way label, by variant (a unit two variants share counts in both): "
          + ", ".join(parts) + "."]
    return a, L


def results_sections(summaries, outcomes, by_variant, labels, unit_source, coverage_note,
                     costs, answers, qtype, cited_ok):
    head = "| | V0 (current) | V1 (strict) | V2 (strict + verify) |"
    rule = "|---|---|---|---|"
    status = ("human-validated" if cited_ok else "LLM-judged, **not validated**")

    def row(name, cell):
        return f"| {name} | " + " | ".join(str(cell(v)) for v in VARIANTS) + " |"

    s = summaries
    n_human = sum(x == "human" for x in unit_source.values())
    L = ["", "## Outcomes (21 answerable and partial questions)", "",
         f"Claim support is human-validated (the gate above). Fully grounded answers and "
         f"citation precision are {status} (secondary kappa). Final labels: {n_human} units "
         f"from the owner, {len(unit_source) - n_human} from the LLM.", "", head, rule,
         row("**fully grounded answers**",
             lambda v: f"{s[v]['fully_grounded']} of {s[v]['questions']}"),
         row("**claim support rate**", lambda v: fmt(s[v]["claim_support_rate"])),
         row("citation precision", lambda v: fmt(s[v]["citation_precision"])),
         row("uncited-claim rate", lambda v: fmt(s[v]["uncited_claim_rate"])),
         row("claims", lambda v: s[v]["claims"]),
         row("answers with claims", lambda v: s[v]["answers_with_claims"]),
         row("supported claims per answer", lambda v: f"{s[v]['supported_per_answer']:.2f}"),
         row("cost of the 25 answers (USD)", lambda v: f"{costs[v]:.5f}")]
    checks = {v: guardrails(s[v], s["v0"]) for v in VARIANTS}

    def verdict(v, key, text):
        return text if v == "v0" else f"{text} ({'pass' if checks[v][key] else 'FAIL'})"

    floor = 0.75 * s["v0"]["supported_per_answer"]
    L += ["", "## Guardrails", "", coverage_note, "", head, rule,
          row("abstention: not-answerable / others",
              lambda v: verdict(v, "abstention",
                                f"{s[v]['correct_abstentions']} of {s[v]['not_answerable']} / "
                                f"{s[v]['wrong_abstentions']} of {s[v]['questions']}")),
          row("partial answers that state what is missing",
              lambda v: verdict(v, "states_missing",
                                f"{s[v]['states_missing']} of {s[v]['partial']}")),
          row(f"supported claims per answer (at least {floor:.2f})",
              lambda v: verdict(v, "supported_per_answer",
                                f"{s[v]['supported_per_answer']:.2f}"))]

    adopted = decide(s, costs)
    L += ["", "## Decision", "",
          (f"**Adopt {adopted.upper()}.**" if adopted != "v0" else "**Keep V0.**")
          + " Rule: among V1 and V2 passing every guardrail, the most fully grounded answers, "
          "then claim support rate, then cost; adopted only if it beats V0.",
          "", "## Paired per-question comparison with V0 (descriptive; exact sign test)", "",
          "| variant | outcome | wins | ties | losses | left out | p |",
          "|---|---|---|---|---|---|---|"]
    scored = sorted(q for q in answers["v0"] if qtype[q] in SCORED_TYPES)
    for v in TREATMENTS:
        for name, x in paired(outcomes[v], outcomes["v0"], scored).items():
            L.append(f"| {v.upper()} | {name.replace('_', ' ')} | {x['wins']} | {x['ties']} | "
                     f"{x['losses']} | {x['left_out']} | {x['p']:.3f} |")

    L += ["", f"## {FALSE_PREMISE}: the question with a false premise", "",
          "The question asks how the hybrid LTR architecture uses GBDT; GBDT is in the "
          "unified LTR paper, not that one."]
    for v in VARIANTS:
        L += ["", f"### {v.upper()}", "", "> " + answers[v][FALSE_PREMISE]["answer"]
              .replace("\n", "\n> "), ""]
        L += [f"- {labels[c['claim_id']]}: {c['claim']}"
              for c in by_variant[v] if c["question_id"] == FALSE_PREMISE] or ["- No claims."]
    return adopted, L


def main():
    os.chdir(ROOT)
    claims = read_jsonl(f"{DIR}/claims.jsonl")
    membership = read_rows(f"{DIR}/membership.csv")
    rows = read_csv(f"{DIR}/claim_labels.csv", LABEL_FIELDS)
    coverage = {r["item_id"]: r["llm_states_missing"] for r in read_rows(f"{DIR}/coverage.csv")}
    sample = {r["claim_id"] for r in read_rows(f"{DIR}/human_sample.csv")}
    qtype = {r["question_id"]: r["type"] for r in read_rows("eval/questions.csv")}
    costs = total_costs(read_rows("results_phase5/costs.csv"))
    answers = read_variants()
    try:
        unit_labels, unit_source = final_labels(rows, sample)
    except ValueError as e:
        sys.exit(f"ERROR: {e}. Run scripts/review_grounding.py")

    summaries, outcomes, by_variant, labels = variant_tables(
        membership, claims, unit_labels, coverage, answers, qtype)
    a, agree = agreement_section(rows, sample, by_variant)
    L = ["# Answer grounding, before and after (Phase 5, development set)", "",
         "Generated by `python scripts/grounding_metrics.py`. Variants, metrics, guardrails "
         "and the decision rule were registered before generation: [README.md](README.md). "
         "The metrics say whether claims are backed by the passages the model was given, not "
         "whether an answer is correct or complete.", "", *agree]
    ok = passes(a["kappa_supported"])
    if not ok:
        L += ["", f"**Change after registration 1: gate failed (kappa "
              f"{fmt(a['kappa_supported'])} < {THRESHOLD:.2f}); comparison closed as "
              "inconclusive; current prompt (V0) stays default.**", "",
              "No variant metric is computed from the LLM labels. The generated answers "
              "(`results_phase5/`), the extracted claims and both sets of labels are kept as "
              "data."]
    else:
        _, sections = results_sections(
            summaries, outcomes, by_variant, labels, unit_source,
            "Whether a partial answer states what is missing is the LLM judge's answer, not "
            "human-validated in this phase.", costs, answers, qtype, passes(a["kappa_cited"]))
        L += sections
    with open(f"{DIR}/results.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
