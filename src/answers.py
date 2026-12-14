"""Answer-level evaluation: parsing, sampling and metrics. No LLM calls.

Definitions are pre-registered in eval/answers/README.md.
"""
import csv
import glob
import json
import os
import random
import re

from src.metrics import is_abstention

LABELS = ("supported_by_cited", "supported_by_other_retrieved", "not_supported")
CITED, OTHER, UNSUPPORTED = LABELS
SEGMENT_KINDS = ("claims", "coverage", "restatement", "framing")
TYPES = ("answerable", "partial")           # not_answerable answers all abstain

SAMPLE_SEED = 20261215
SAMPLE_SIZE = 40
# Target claims per LLM label in the validation sample.
SAMPLE_TARGETS = {UNSUPPORTED: 14, OTHER: 13, CITED: 13}

CITATION_RE = re.compile(r"\[Passage (\d+)\]")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"*])")
LIST_NUMBER = re.compile(r"^\d+\.\s+")


# ------------------------------------------------------------ the answers

def split_sentences(answer):
    """Sentences and list items of an answer, in order. A line is never joined
    to another; a list number such as "1. " stays with its item."""
    out = []
    for line in answer.split("\n"):
        line = line.strip()
        if not line:
            continue
        number = LIST_NUMBER.match(line)
        head = number.group(0) if number else ""
        parts = SENTENCE_BREAK.split(line[len(head):])
        parts[0] = head + parts[0]
        out += [p.strip() for p in parts if p.strip()]
    return out


def citations(sentence):
    return sorted({int(n) for n in CITATION_RE.findall(sentence)})


def paragraph_citations(answer):
    """Citations per sentence under amendment 1: a marker also covers the earlier
    sentences of its paragraph (one line), back to the previous marker. Returns a
    list aligned with split_sentences(answer)."""
    out = []
    for line in answer.split("\n"):
        sentences = split_sentences(line)
        cover = [citations(s) for s in sentences]
        for i in range(len(cover) - 2, -1, -1):
            if not cover[i]:
                cover[i] = cover[i + 1]
        out += cover
    return out


def read_answers(results_dir="results_25_final"):
    """{question_id: {"answer": str, "previews": [(source, page, first 300 chars)]}}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "[0-9][0-9]_*.txt"))):
        with open(path, encoding="utf-8") as f:
            text = f.read().replace("\r\n", "\n")
        section, answer = text.split("\nANSWER:\n", 1)
        previews = [(os.path.basename(src.replace("\\", "/")), int(page), body)
                    for src, page, body in re.findall(
                        r"^Source: ([^\n]*), Page: (\d+)\n(.*?)\.\.\.\n(?=\n--- |\n=====|\n?\Z)",
                        section + "\n", re.S | re.M)]
        expected = int(re.search(r"^Retrieved (\d+) passages", section, re.M).group(1))
        if len(previews) != expected:
            raise ValueError(f"{path}: parsed {len(previews)} passages, header says {expected}")
        out[f"q{int(os.path.basename(path)[:2]):02d}"] = {"answer": answer.strip(),
                                                          "previews": previews}
    return out


def read_passages(answers, run_path="eval/runs/full.jsonl", pool_path="eval/pool.jsonl"):
    """Full text of the passages behind each committed answer, in [Passage N] order.

    Chunk IDs come from the `full` run file and text from the judged pool; each
    passage is checked against the source, page and 300-character preview stored
    in the result file.
    """
    with open(pool_path, encoding="utf-8") as f:
        text_by_id = {r["chunk_id"]: r["text"] for r in map(json.loads, f)}
    with open(run_path, encoding="utf-8") as f:
        final = {ln["question_id"]: [e["chunk_id"] for e in ln["final"]]
                 for ln in map(json.loads, f)}
    out = {}
    for qid, a in answers.items():
        if len(final[qid]) != len(a["previews"]):
            raise ValueError(f"{qid}: run file and result file differ in passage count")
        out[qid] = []
        for n, (cid, (source, page, preview)) in enumerate(zip(final[qid], a["previews"]), 1):
            text = text_by_id[cid]
            if text[:300] != preview:
                raise ValueError(f"{qid} passage {n}: text does not match the result file")
            out[qid].append({"n": n, "chunk_id": cid, "source": source, "page": page,
                             "text": text})
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def build_claims(answers, segments):
    """One record per claim, from the hand segmentation of every sentence.

    `segments`: {"question_id", "sentence" (1-based), "kind", "claims": [text, ...]}.
    Every sentence of every non-abstaining answer must appear exactly once.
    "citations" are those in the claim's sentence (the registered rule),
    "citations_amended" those of amendment 1.
    """
    by_key = {}
    for s in segments:
        key = (s["question_id"], s["sentence"])
        if key in by_key:
            raise ValueError(f"{key}: segmented twice")
        if s["kind"] not in SEGMENT_KINDS:
            raise ValueError(f"{key}: unknown kind {s['kind']!r}")
        if bool(s.get("claims")) != (s["kind"] == "claims"):
            raise ValueError(f"{key}: claims must be given exactly for kind 'claims'")
        by_key[key] = s
    claims, used = [], set()
    for qid in sorted(answers):
        answer = answers[qid]["answer"]
        if is_abstention(answer):
            continue
        n_passages = len(answers[qid]["previews"])
        number = 0
        amended = paragraph_citations(answer)
        for i, sentence in enumerate(split_sentences(answer), 1):
            key = (qid, i)
            if key not in by_key:
                raise ValueError(f"{key}: not segmented: {sentence[:60]!r}")
            used.add(key)
            cited = citations(sentence)
            if cited and not 1 <= min(cited) <= max(cited) <= n_passages:
                raise ValueError(f"{key}: cites a passage that was not retrieved: {cited}")
            for text in by_key[key].get("claims", []):
                number += 1
                claims.append({"claim_id": f"{qid}-c{number:02d}", "question_id": qid,
                               "sentence": i, "claim": text, "citations": cited,
                               "citations_amended": amended[i - 1]})
    extra = set(by_key) - used
    if extra:
        raise ValueError(f"segments that match no sentence: {sorted(extra)}")
    return claims


def changed_by_amendment(claim):
    return claim["citations_amended"] != claim["citations"]


def amended_view(claims):
    """The claims with amendment 1's citations as "citations"."""
    return [{**c, "citations": c["citations_amended"]} for c in claims]


def llm_amended(claim, label, cited_yes_no):
    """The LLM label under amendment 1. Supported vs not never changes."""
    if not changed_by_amendment(claim) or label == UNSUPPORTED:
        return label
    return CITED if cited_yes_no[claim["claim_id"]] == "yes" else OTHER


def human_under_both(claim, label, labelled_before, extra):
    """(registered-rule label, amended-rule label) from the owner's human_label.

    A label entered before the amendment was given under the registered rule; one
    entered after it, under the amended rule. A claim uncited under the
    registered rule can never be supported_by_cited there.
    """
    if not changed_by_amendment(claim) or label == UNSUPPORTED:
        return label, label
    if labelled_before:
        return label, CITED if extra[claim["claim_id"]] == "yes" else OTHER
    return OTHER if label == CITED else label, label


# ------------------------------------------------------------ sampling

def split_total(total, sizes):
    """Largest-remainder split of `total` over {name: size}, at most size each."""
    total = min(total, sum(sizes.values()))
    pool = sum(sizes.values())
    if pool == 0:
        return {k: 0 for k in sizes}
    quota = {k: total * v / pool for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (alloc[k] - quota[k], str(k)))[:total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def at_least_one(total, sizes):
    """split_total, but every non-empty part gets at least 1 if `total` allows."""
    alloc = split_total(total, sizes)
    for k in sorted(alloc, key=str):
        if alloc[k] == 0 and sizes[k] > 0:
            donor = max(sorted(alloc, key=str), key=lambda j: alloc[j])
            if alloc[donor] > 1:
                alloc[donor] -= 1
                alloc[k] = 1
    return alloc


def allocate(stratum_sizes, targets=SAMPLE_TARGETS, total=SAMPLE_SIZE):
    """{(type, label): n}. Each label gets its target or all it has; places left
    over go to the other labels in proportion to what they still hold. Within a
    label, places are split across question types in proportion to size."""
    have = {lab: sum(v for (_, k), v in stratum_sizes.items() if k == lab) for lab in LABELS}
    per_label = {lab: min(targets[lab], have[lab]) for lab in LABELS}
    short = min(total, sum(have.values())) - sum(per_label.values())
    spare = split_total(short, {lab: have[lab] - per_label[lab] for lab in LABELS})
    alloc = {}
    for lab in LABELS:
        sizes = {key: v for key, v in stratum_sizes.items() if key[1] == lab}
        alloc.update(at_least_one(per_label[lab] + spare[lab], sizes))
    return alloc


def draw_sample(claims, llm_labels, qtype, seed=SAMPLE_SEED):
    """Claim IDs for blind labelling, in review order."""
    strata = {}
    for c in claims:
        key = (qtype[c["question_id"]], llm_labels[c["claim_id"]])
        strata.setdefault(key, []).append(c["claim_id"])
    alloc = allocate({k: len(v) for k, v in strata.items()})
    rng = random.Random(seed)
    picked = []
    for key in sorted(strata):
        picked += rng.sample(sorted(strata[key]), alloc[key])
    rng.shuffle(picked)
    return picked


# ------------------------------------------------------------ metrics

def ratio(num, den):
    return num / den if den else None


def claim_metrics(claims, labels):
    """Pooled claim-level metrics for a list of claims with final labels."""
    cited = [c for c in claims if c["citations"]]
    return {"claims": len(claims),
            "claim_support_rate": ratio(sum(labels[c["claim_id"]] != UNSUPPORTED
                                            for c in claims), len(claims)),
            "citation_precision": ratio(sum(labels[c["claim_id"]] == CITED for c in cited),
                                        len(cited)),
            "uncited_claim_rate": ratio(len(claims) - len(cited), len(claims))}


def fully_grounded(claims, labels):
    """(question IDs whose every claim is supported_by_cited, number with claims)."""
    by_q = {}
    for c in claims:
        by_q.setdefault(c["question_id"], []).append(labels[c["claim_id"]] == CITED)
    return sorted(q for q, flags in by_q.items() if all(flags)), len(by_q)


# ------------------------------------------------------------ labels files

LABEL_FIELDS = ["claim_id", "llm_label", "llm_reason", "human_label", "notes"]
LLM_AMENDED_FIELDS = ["claim_id", "llm_cited", "llm_reason"]
HUMAN_AMENDED_FIELDS = ["claim_id", "human_cited"]
# Claims the owner had labelled when amendment 1 was recorded.
LABELLED_BEFORE_AMENDMENT = ("q01-c02",)

COVERAGE_FIELDS = ["question_id", "llm_states_missing", "llm_reason", "human_states_missing",
                   "notes"]


def read_csv(path, fields):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def write_csv(path, fields, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
