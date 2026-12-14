# Historical: hand-judged figures (not reproducible)

> The figures in this file were judged by hand during development, without saved per-passage labels. **They cannot be recomputed from this repo** and are superseded by the Evaluation section of the [README](../README.md). They are kept as a record of how the project developed. The question split quoted then (15 / 5 / 5) has since been corrected to 16 / 5 / 4.

Headline figures as first reported (25 questions, manually judged):

| Metric | Result |
|---|---|
| Retrieval precision, semantic search only | ~55% |
| Retrieval precision, hybrid retrieval + cross-encoder re-ranking | ~85% |
| Answers with unsupported claims (final configuration) | 0 of 25 (manually checked against the retrieved passages) |

## Retrieval precision

Precision is an informal, manual measure: for each question I read the retrieved results and judged whether they were relevant to it. I did not record per-passage labels or script the calculation, so the figures are approximate (hence "~") and cannot be recomputed from this repo.

| Run | Retrieval | Precision |
|---|---|---|
| 1 | Semantic search only | ~55% |
| 2 | + Reference filter | ~55% |
| 3 | + BM25 and RRF + cross-encoder re-ranking | ~85% |

The reference filter cleaned the text but did not change precision. BM25 + RRF and the cross-encoder were evaluated together in run 3, so there is no separate number for BM25 + RRF alone. Adding the score cutoff and the 10-passage limit afterwards left the figure at ~85%.

## Final configuration: answer outcomes (25 questions, manually judged)

| Outcome | Count |
|---|---|
| Correct full answer | 10 |
| Correct partial answer (states what the corpus does not cover) | 11 |
| Correct refusal (question not answerable from the corpus) | 4 |
| Incorrect refusal | 0 |
| Unsupported or hallucinated claim | 0 |
| Average passages per query | 5.5 |

Raw outputs for every question are in `results_25_final/`.

## Groundedness check

I read each of the 25 answers against its retrieved passages and flagged any claim the passages did not support; none were found. This measures **groundedness**, meaning the model stayed within the context it was given. It does not measure **correctness**: an answer can be faithful to the retrieved text and still be wrong if the retrieved text was only partly relevant (precision is about 85%, not 100%).

> **Later measurement (Phase 4): this claim was wrong.** The same answers were split into claims and checked against their retrieved passages ([eval/answers/results.md](answers/results.md)): 115 of 138 claims are supported by a retrieved passage, so 23 are not, and the "0 unsupported claims" figure above does not hold. 4 of 21 answers are fully grounded, meaning every claim is supported by the passage it cites (under the amended citation rule; 2 of 21 under the registered one).

## What the evaluation does and does not show

- The 25 questions were also used to guide development, so they are a development set, not a held-out test. The numbers show the effect of each change on this corpus, not performance on unseen questions.
- 25 questions is a sanity check, not statistical evidence. A single question moves a percentage by 4 points.
- Judgments were made by one person (me), with no second annotator.
- Precision was judged by hand without saved labels (see above), and the outputs of the earlier stages were not kept, so only the final configuration can be inspected in this repo.
