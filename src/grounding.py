"""Phase 5: pure logic for comparing the answer variants. No LLM calls.

Definitions are pre-registered in eval/grounding/README.md.
"""
import random
from math import comb

from src.answers import (CITED, LABELS, OTHER, UNSUPPORTED, allocate, build_claims,
                         claim_metrics, fully_grounded, read_answers)
from src.metrics import is_abstention

VARIANTS = ("v0", "v1", "v2")
TREATMENTS = ("v1", "v2")
SCORED_TYPES = ("answerable", "partial")
SEED = 20261216
SAMPLE_PER_VARIANT = 10
SAMPLE_TARGETS = {UNSUPPORTED: 4, OTHER: 3, CITED: 3}

MIN_STATES_MISSING = 4          # partial answers, of 5
MIN_SUPPORTED_RATIO = 0.75      # supported claims per answer, relative to V0


def read_variants(root="results_phase5"):
    return {v: read_answers(f"{root}/{v}") for v in VARIANTS}


# ------------------------------------------------------------ items, claims, units

def build_items(answers_by_variant, seed=SEED):
    """(items, membership). An item is a distinct non-abstaining answer to one
    question, under an opaque ID in shuffled order; membership says which item
    each variant gave for each question ("" if it abstained)."""
    distinct = sorted({(q, a["answer"]) for answers in answers_by_variant.values()
                       for q, a in answers.items() if not is_abstention(a["answer"])})
    random.Random(seed).shuffle(distinct)
    ids = {key: f"i{n:03d}" for n, key in enumerate(distinct, 1)}
    items = [{"item_id": ids[k], "question_id": k[0], "answer": k[1]} for k in distinct]
    membership = [{"variant": v, "question_id": q,
                   "item_id": ids.get((q, answers_by_variant[v][q]["answer"]), "")}
                  for v in sorted(answers_by_variant)
                  for q in sorted(answers_by_variant[v])]
    return items, membership


def build_item_claims(items, n_passages, segments):
    """One record per claim of every item. `segments` are tagged sentences:
    {"item_id", "sentence", "kind", "claims"}. Citations follow Phase 4's
    amendment 1."""
    answers = {i["item_id"]: {"answer": i["answer"],
                              "previews": [None] * n_passages[i["question_id"]]}
               for i in items}
    qid = {i["item_id"]: i["question_id"] for i in items}
    claims = build_claims(answers, [{**s, "question_id": s["item_id"]} for s in segments])
    return [{"claim_id": c["claim_id"], "item_id": c["question_id"],
             "question_id": qid[c["question_id"]], "sentence": c["sentence"],
             "claim": c["claim"], "citations": c["citations_amended"]} for c in claims]


def unit_key(claim):
    return claim["question_id"], claim["claim"], tuple(claim["citations"])


def build_units(claims, seed=SEED):
    """(units, claims with "unit_id"). Claims with the same question, text and
    citations are one unit, labelled once."""
    keys = sorted({unit_key(c) for c in claims})
    random.Random(seed).shuffle(keys)
    ids = {k: f"u{n:04d}" for n, k in enumerate(keys, 1)}
    units = [{"unit_id": ids[k], "question_id": k[0], "claim": k[1], "citations": list(k[2])}
             for k in keys]
    return units, [{**c, "unit_id": ids[unit_key(c)]} for c in claims]


def variant_claims(variant, membership, claims):
    """The claims of one variant's answers."""
    items = {m["item_id"] for m in membership if m["variant"] == variant and m["item_id"]}
    return [c for c in claims if c["item_id"] in items]


def draw_sample(membership, claims, llm_labels, qtype, seed=SEED):
    """Unit IDs for blind labelling, in review order: SAMPLE_PER_VARIANT drawn
    for each variant in turn, stratified by question type and LLM label."""
    rng = random.Random(seed)
    picked, taken = [], set()
    for variant in VARIANTS:
        strata = {}
        units = {c["unit_id"]: c["question_id"]
                 for c in variant_claims(variant, membership, claims)}
        for unit, q in units.items():
            if unit not in taken:
                strata.setdefault((qtype[q], llm_labels[unit]), []).append(unit)
        alloc = allocate({k: len(v) for k, v in strata.items()}, targets=SAMPLE_TARGETS,
                         total=SAMPLE_PER_VARIANT)
        for key in sorted(strata):
            drawn = rng.sample(sorted(strata[key]), alloc[key])
            picked += drawn
            taken.update(drawn)
    rng.shuffle(picked)
    return picked


# ------------------------------------------------------------ outcomes

def question_outcomes(claims, labels):
    """{question_id: (fully grounded, claim support rate)} for answers with claims."""
    by_q = {}
    for c in claims:
        by_q.setdefault(c["question_id"], []).append(labels[c["claim_id"]])
    return {q: (all(x == CITED for x in labs),
                sum(x != UNSUPPORTED for x in labs) / len(labs))
            for q, labs in by_q.items()}


def summarise(claims, labels, abstained, qtype, states_missing):
    """One variant's figures. `claims` and `labels` cover its answers only;
    `abstained` and `states_missing` are {question_id: bool}."""
    scored = [q for q in abstained if qtype[q] in SCORED_TYPES]
    mine = [c for c in claims if c["question_id"] in set(scored)]
    out = claim_metrics(mine, labels)
    grounded, with_claims = fully_grounded(mine, labels)
    supported = sum(labels[c["claim_id"]] != UNSUPPORTED for c in mine)
    na = [q for q in abstained if qtype[q] == "not_answerable"]
    partial = [q for q in abstained if qtype[q] == "partial"]
    out.update(
        questions=len(scored), fully_grounded=len(grounded), answers_with_claims=with_claims,
        supported_claims=supported, supported_per_answer=supported / len(scored),
        correct_abstentions=sum(abstained[q] for q in na), not_answerable=len(na),
        wrong_abstentions=sum(abstained[q] for q in scored),
        states_missing=sum(states_missing[q] for q in partial), partial=len(partial))
    return out


def guardrails(summary, control):
    """{name: passed} for one variant against V0's summary."""
    return {
        "abstention": (summary["correct_abstentions"] == summary["not_answerable"]
                       and summary["wrong_abstentions"] == 0),
        "states_missing": summary["states_missing"] >= MIN_STATES_MISSING,
        "supported_per_answer": (summary["supported_per_answer"]
                                 >= MIN_SUPPORTED_RATIO * control["supported_per_answer"]),
    }


def decide(summaries, costs):
    """The variant to adopt, by the registered rule; "v0" if none beats it."""
    def rank(v):
        return summaries[v]["fully_grounded"], summaries[v]["claim_support_rate"] or 0.0

    passing = [v for v in TREATMENTS
               if all(guardrails(summaries[v], summaries["v0"]).values())]
    if not passing:
        return "v0"
    best = min(passing, key=lambda v: (-rank(v)[0], -rank(v)[1], costs[v]))
    return best if rank(best) > rank("v0") else "v0"


def sign_test(wins, losses):
    """Exact two-sided sign test; ties are left out."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def paired(variant, control, questions):
    """Per-question wins, ties and losses of `variant` against `control` (both
    from question_outcomes) on the two primary outcomes."""
    grounded = {"wins": 0, "ties": 0, "losses": 0, "left_out": 0}
    support = {"wins": 0, "ties": 0, "losses": 0, "left_out": 0}

    def tally(out, a, b):
        out["wins" if a > b else "losses" if a < b else "ties"] += 1

    for q in questions:
        tally(grounded, variant.get(q, (False, None))[0], control.get(q, (False, None))[0])
        if q in variant and q in control:
            tally(support, variant[q][1], control[q][1])
        else:
            support["left_out"] += 1
    for out in (grounded, support):
        out["p"] = sign_test(out["wins"], out["losses"])
    return {"fully_grounded": grounded, "claim_support_rate": support}


assert set(SAMPLE_TARGETS) == set(LABELS)
