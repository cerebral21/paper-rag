"""Retrieval metrics over graded relevance labels (0 = not relevant,
1 = related and partly useful, 2 = directly answers / key part of the answer).

Conventions (agreed at Checkpoint 0/1):
- `ranked` is a list of chunk_ids, best first. `labels` maps chunk_id -> grade
  for every judged pair of ONE question (the whole judged pool for it).
- Unlabelled passages count as non-relevant (grade 0); judged_at_k reports
  how much of the top k was actually labelled.
- Binary relevance: grade >= threshold. Lenient threshold = 1 (primary),
  strict threshold = 2.
- precision_at_k divides by k, even when fewer than k passages were returned.
- recall is POOLED recall: relative to all relevant passages in the judged pool.
- nDCG gain is 2**grade - 1; the ideal DCG is built from ALL judged grades
  for the question, not only the ones this run retrieved.
- Functions return None where a metric is undefined (no relevant passage in
  the pool, or an empty list where a ratio over the list is needed).
"""
import math

LENIENT = 1
STRICT = 2


def _grade(labels, cid):
    return labels.get(cid, 0)


def _is_rel(labels, cid, threshold):
    return _grade(labels, cid) >= threshold


def n_relevant(labels, threshold):
    return sum(1 for g in labels.values() if g >= threshold)


def precision_at_k(ranked, labels, k, threshold=LENIENT):
    return sum(_is_rel(labels, c, threshold) for c in ranked[:k]) / k


def recall_at_k(ranked, labels, k, threshold=LENIENT):
    """Pooled recall@k. None if the pool has no relevant passage."""
    total = n_relevant(labels, threshold)
    if total == 0:
        return None
    return sum(_is_rel(labels, c, threshold) for c in ranked[:k]) / total


def mrr_at_k(ranked, labels, k, threshold=LENIENT):
    """Reciprocal rank of the first relevant passage in the top k (0 if none).
    None if the pool has no relevant passage."""
    if n_relevant(labels, threshold) == 0:
        return None
    for i, c in enumerate(ranked[:k], start=1):
        if _is_rel(labels, c, threshold):
            return 1.0 / i
    return 0.0


def dcg_at_k(grades, k):
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(grades[:k], start=1))


def ndcg_at_k(ranked, labels, k):
    """nDCG@k with ideal DCG from every judged grade for the question.
    None if the pool has no passage with grade > 0."""
    ideal = dcg_at_k(sorted(labels.values(), reverse=True), k)
    if ideal == 0:
        return None
    return dcg_at_k([_grade(labels, c) for c in ranked], k) / ideal


def judged_at_k(ranked, labels, k):
    """Share of the top k (of what was actually returned) that has a label.
    None for an empty list."""
    top = ranked[:k]
    if not top:
        return None
    return sum(c in labels for c in top) / len(top)


def returned_set_precision(returned, labels, threshold=LENIENT):
    """Precision of a variable-size returned set (e.g. what reaches the LLM).
    None if nothing was returned."""
    if not returned:
        return None
    return sum(_is_rel(labels, c, threshold) for c in returned) / len(returned)


def mean_defined(values):
    """(mean, n) over the values that are not None; (None, 0) if none are."""
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


ABSTENTION_PREFIX = "I don't have enough information in the provided documents"


def is_abstention(answer):
    """True for the fixed no-passages message and for the LLM's own refusal,
    both of which start with ABSTENTION_PREFIX. Partial answers do not."""
    return answer.strip().startswith(ABSTENTION_PREFIX)
