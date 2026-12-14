# Answer grounding, before and after: pre-registration (Phase 5)

Written and committed **before** any answer was generated. Anything decided
later is added under "Changes after registration", with its date and what had
been seen at that point.

**Question.** Does a stricter prompt, or a stricter prompt plus a verification
pass, make GPT-4o-mini's answers better grounded in the passages it is given,
without refusing more or saying much less? The questions are a **development
set**, and Phase 4 (`eval/answers/`) already showed which kinds of unsupported
claim the current prompt produces on them; the strict prompt was written with
those kinds in mind. The result therefore says nothing about unseen questions.

## Variants

All use `gpt-4o-mini`, temperature 0, `max_tokens` 1024, and the same passages:
the `final` set of each question in the committed `eval/runs/full.jsonl`
(MiniLM), with chunk text from `eval/pool.jsonl`, in that order. A question with
no passages gets the fixed abstention message and no LLM call. Source paths in
the prompt are repo-relative with forward slashes.

| variant | what it does |
|---|---|
| V0 | the current prompt (`src/generation.py:build_prompt` at commit `d74dc6e`), run again as the control |
| V1 | the strict prompt below |
| V2 | V1's answer, then a second call that checks it against the passages (prompt below). An abstaining V1 answer is kept as it is |

"Keeping the citations" and the exception for statements about what is missing
are how "every sentence ends with a citation" is implemented: a sentence about
what the passages do not say has nothing to cite, and is not a claim.

### V1 prompt

`{context}` and `{query}` are filled exactly as in V0.

<!-- prompt:v1 -->
```text
You are a technical documentation assistant. Answer the user's question using
only the context passages below.

Rules:
- Every sentence ends with the citation of the passage or passages that support
  it, e.g. [Passage 1] or [Passage 1][Passage 3]. Do not write a sentence that
  no passage supports.
- State only what the passages say. Do not add background, definitions,
  explanations, comparisons or judgements of your own, even if you know them to
  be true.
- Check what the question takes for granted. If it assumes something that the
  passages do not show, or that they contradict, say so first, and say what the
  passages do show.
- If the passages answer only part of the question, answer that part and then
  state what is missing: which parts of the question the passages do not cover.
  A sentence about what is missing needs no citation.
- If the passages contain nothing that answers any part of the question, reply
  with exactly: "I don't have enough information in the provided documents to
  answer this question."

Context:
{context}

Question: {query}

Answer:
```

### V2 verification prompt

`{answer}` is V1's answer.

<!-- prompt:v2 -->
```text
You are checking an answer against the passages it was written from.

Take the answer one sentence at a time and compare each sentence with the
passage or passages it cites:
- If the cited passages state or directly imply all of it, keep it as it is.
- If they support only part of it, rewrite it so that it says only that part.
- If they do not support it but another passage does, change the citation.
- Otherwise remove it.
Do not add information. Keep the [Passage N] citations. Keep sentences that only
say what the passages do not cover, or that the question assumes something the
passages do not show, unless a passage shows they are wrong. Reply with the
revised answer only, with no commentary. If no sentence about the subject is
left, reply with exactly: "I don't have enough information in the provided
documents to answer this question."

Context:
{context}

Question: {query}

Answer to check:
{answer}

Revised answer:
```

Outputs are saved in `results_phase5/<variant>/`, in the layout of
`results_25_final/`.

## Spending

The owner approved a cap of **$0.30** for this phase. Every call goes through
the guard in `src/llm.py`, with its own cache and ledger under
`.llm_cache/phase5/`. The generation script prints an upper-bound estimate
first and stops if it, plus what has been spent, exceeds the cap.

## Claims

Every distinct answer is an item: identical answers to the same question from
different variants are one item, so they are split and labelled once. Items are
shuffled and given opaque IDs. Abstaining answers have no claims.

- **Extraction.** `src/answers.py:split_sentences` splits each item into
  sentences. One isolated subagent in a fresh context tags each sentence
  `claims`, `coverage`, `restatement` or `framing` and writes the atomic claims,
  with the rules of Phase 4 (`eval/answers/README.md`, "Unit: claims"). It sees
  the questions and answer sentences only, no passages.
- **Citations.** The amended Phase 4 rule, applied by script: a `[Passage N]`
  marker covers its own sentence and the earlier sentences of its paragraph,
  back to the previous marker.
- **Labelling.** Claims with the same question, text and citations are one unit.
  A second isolated subagent labels every unit `supported_by_cited`,
  `supported_by_other_retrieved` or `not_supported` with the Phase 4 rubric,
  seeing the question, the passages, the claim and its citation numbers. It also
  answers, for each partial-question item, whether the answer says explicitly
  that some part of what the question asks is not covered.
- Both subagent prompts are in [judge_prompts.md](judge_prompts.md). Neither
  subagent is given variant names, this file, or any metric. The harness may
  load the project brief (`CLAUDE.md`) into their context, which they are told
  not to use; it does not describe this phase while they run.

## Outcomes

Over the 21 answerable and partial questions.

**Primary**

| metric | definition |
|---|---|
| fully grounded answers | answers with at least one claim in which every claim is `supported_by_cited` |
| claim support rate | claims not labelled `not_supported` / all claims, pooled |

**Secondary**

| metric | definition |
|---|---|
| citation precision | claims labelled `supported_by_cited` / claims with at least one citation |
| uncited-claim rate | claims with no citation / all claims |

## Guardrails

V1 or V2 can be adopted only if all of these hold:

1. abstention on 4 of 4 not-answerable questions, and on 0 of the 21 others;
2. at least 4 of the 5 partial answers say what is missing (the LLM judge's
   answer; in Phase 4 it agreed with the owner on 5 of 5);
3. supported claims per answer at least 75% of V0's. It is the number of claims
   not labelled `not_supported`, divided by 21, so an abstention counts as zero.

## Decision rule

Among V1 and V2, take those that pass every guardrail. Adopt the one with the
most fully grounded answers; on a tie, the higher claim support rate; still
tied, the cheaper one (actual USD for its 25 answers; V2 includes V1's calls).
It is adopted only if it **beats V0**: more fully grounded answers than V0, or as
many and a higher claim support rate. Otherwise V0 stays, and that is reported.

## Analysis

For V1 and V2 against V0, per question, wins, ties and losses on each primary
outcome (fully grounded: yes beats no; support rate: higher wins; a question
where either answer has no claims is left out of the support-rate comparison and
counted), with an exact two-sided sign test on wins against losses. It is
**descriptive only**: n is small and nothing is corrected for multiple
comparisons. q22, whose question rests on a false premise, is reported for each
variant.

## Validation

- **Human sample:** 30 claim units, 10 drawn for each variant, stratified by the
  LLM's label (target per variant: 4 `not_supported`, 3
  `supported_by_other_retrieved`, 3 `supported_by_cited`; a label with fewer
  units is taken whole and its places go to the others) and, within a label, by
  question type. Variants are drawn in the order V0, V1, V2, and a unit already
  drawn is not drawn again. Seed 20261216. The sample is committed and pushed
  before any human label.
- The owner labels it blind with `python scripts/review_grounding.py`, which
  shows the question, passages, claim and citation numbers: no variant, no LLM
  label, no whole answer. The claim's own wording and citations are visible,
  and may hint at which prompt wrote it.
- **Gate:** binary Cohen's kappa, supported (either kind) against
  `not_supported`, on the 30 units: **at least 0.70**. If lower or undefined,
  the work stops and is reported.
- **Secondary:** kappa for `supported_by_cited` against the rest. If below 0.70,
  citation precision and fully grounded answers are reported as LLM-judged, not
  validated; the decision rule is still applied as written.
- **Final labels:** the owner's label inside the sample, the LLM's outside it.
  A unit's label applies to every answer that contains it.
- **Also reported:** raw agreement (overall and by variant) and the 3 x 3
  confusion matrix.

## Judge runs (2026-12-14, before any human label)

Two Claude Sonnet 5.5 subagents, each in a fresh context, one to extract claims
(57 distinct answers) and one to label them (280 units, 12 yes/no items). Their
transcripts show file access only inside their own temporary folders. As in
Phase 4, the harness may have loaded the project brief into their context.

**Departure from the registered labelling prompt.** The prompt as sent had one
sentence that `judge_prompts.md` does not: "Read the passages and claims and decide each
label yourself; do not label by keyword-matching scripts." Folder paths were
also written out in full in both prompts. No answer had been labelled by
anyone when it was added, and nothing else changed.

## Changes after registration

**Change after registration 1 (2026-12-14): gate failed (kappa 0.507 < 0.70);
comparison closed as inconclusive; current prompt (V0) stays default.** Decided
by the owner after seeing the agreement statistics in [results.md](results.md)
and a description of the disagreements. No variant metric was computed. The
guardrails, decision rule and paired analysis above were not applied. The
generated answers, claims and labels are kept as data.
