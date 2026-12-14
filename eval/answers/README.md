# Answer-level evaluation: pre-registration

Written and committed **before** any claim was extracted or labelled. Anything
decided later is added under "Changes after registration", with its date and
what had been seen at that point.

**What is evaluated.** The 25 committed answers in `results_25_final/`
(GPT-4o-mini). Nothing is regenerated and no OpenAI call is made. The questions
are a **development set**. The metrics ask whether an answer's claims are backed
by the passages the model was given. They do not ask whether the answer is
correct or complete.

**Which answers.** An answer *abstains* if it starts with "I don't have enough
information in the provided documents" (`src/metrics.py:is_abstention`).
Abstaining answers have no claims. The rest are split into claims.

## Unit: claims

`src/answers.py:split_sentences` splits each non-abstaining answer into sentences
and list items. Every one of them is tagged by hand in `segments.jsonl` as one of:

| kind | meaning |
|---|---|
| `claims` | holds one or more atomic factual claims about the subject |
| `coverage` | says only what the documents do not cover, or cover without explaining |
| `restatement` | only repeats claims already made in the same answer |
| `framing` | a lead-in or transition with no assertion of its own |

Extraction rules:

1. An atomic claim is one assertion that could be true or false on its own.
   Distinct properties, effects or causal links are separate claims. A list that
   answers one "which ones?" is one claim.
2. A claim is written so it can be read alone (pronouns replaced by their
   referent), without adding to or strengthening the answer's words.
3. "The documents state that X" is the claim X. "The documents do not say X" is
   coverage. A sentence that does both holds claims (the positive part only).
4. A summary that adds anything new is a claim, not a restatement.

**Citations.** A claim's citations are the `[Passage N]` markers in its own
sentence or list item, taken by script. A marker does not carry over to other
sentences, so a claim in a sentence without a marker is **uncited**, even if a
later sentence of the same paragraph has one.

**Who extracts.** The main Claude Code session, from the answer text alone,
before comparing any claim with any passage. That session had worked on the
retrieval system, so it is not independent of it.

## Claim labels

Judged against the retrieved passages of that question only (full chunk text,
with each passage's file name and page, which the model also saw), not against
knowledge of the papers or the field.

| label | meaning |
|---|---|
| `supported_by_cited` | the cited passages, taken together, state or directly entail the whole claim |
| `supported_by_other_retrieved` | the cited passages do not (or nothing is cited), but the retrieved passages do |
| `not_supported` | the retrieved passages do not support the whole claim: missing, only partly there, stated more strongly than the text, or contradicted |

**States what is missing** (partial questions, one yes/no per answer): yes if
the answer says explicitly that some part of *what the question asks* is not
covered by the documents.

## Metrics

By question type (answerable, partial) and for both together. Claims are pooled
within a type; claims of one answer are not independent.

| metric | definition |
|---|---|
| claim support rate | claims not labelled `not_supported` / all claims |
| citation precision | claims labelled `supported_by_cited` / claims with at least one citation |
| uncited-claim rate | claims with no citation / all claims |
| fully grounded answers | non-abstaining answers in which every claim is `supported_by_cited` (an uncited claim prevents it), out of those with claims |
| correct abstention | not-answerable questions whose answer abstains; also reported: answerable or partial questions whose answer abstains |
| states what is missing | partial-question answers judged yes |

## Validation

- **LLM judge:** one isolated subagent in a fresh context labels every claim and
  the yes/no items. For claims it sees the question, the passages, the claim
  text and the claim's citation numbers only. For the yes/no items it sees the
  question and the answer text, which the owner also sees. Its prompt is in
  `judge_prompt.md`.
- **Human sample:** 40 claims, seed 20261215, stratified by question type and LLM
  label (`src/answers.py:allocate`): target 14 `not_supported`, 13
  `supported_by_other_retrieved`, 13 `supported_by_cited`; a label with fewer
  claims is taken whole and its places go to the others. Within a label, places
  are split across question types in proportion to size, with at least one for
  every non-empty type. The owner labels them
  blind with `python scripts/review_claims.py`. The rarer LLM labels are
  over-represented, so the sample's mix is not the answers' mix.
- **Yes/no items:** the owner judges all of them blind.
- **Threshold:** binary Cohen's kappa between the owner and the LLM, supported
  (either kind) against `not_supported`, on the 40 claims, unweighted:
  **at least 0.70**. If it is lower, or undefined, the work stops and is
  reported; no metric is computed from the LLM labels.
- **The cited/other split is validated separately,** because the threshold above
  cannot see it. Binary kappa, `supported_by_cited` against the other two, must
  also reach 0.70 for citation precision and fully grounded answers to be
  reported as human-validated. Otherwise they are reported as LLM-judged, not
  validated. This does not stop the work.
- **Final labels:** the owner's blind label inside the sample, the LLM's label
  outside it. There is no adjudication pass.
- **Also reported:** raw agreement, the 3 x 3 confusion matrix, agreement on the
  yes/no items, and an estimate of how many LLM labels would flip between
  supported and not supported (the stratified estimator of
  `scripts/agreement.py`). With 40 claims, kappa is very uncertain.

## Judge run (2026-12-14, before any human label)

One Claude Sonnet 5.5 subagent in a fresh context, with the prompt in
`judge_prompt.md`. Its transcript shows file reads, writes and shell commands
only inside its temporary folder. The harness may have loaded the project brief
(`CLAUDE.md`) into its context, which the prompt told it not to use. The Phase 2
relevance judge was Claude Opus 5.5.

The sample has 30 claims from answerable questions (14 questions) and 10 from
partial questions (all 5). **Do not open `claim_labels.csv` or
`partial_coverage.csv` before the blind pass is finished.**

## Changes after registration

### Amendment 1 (2026-12-14): a citation marker also covers earlier sentences of its paragraph

Approved by the owner before any metric was computed.

**What had been seen.** The owner had labelled 1 claim of the sample
(`q01-c02`, the first in review order). No label values, the owner's or the
LLM's, had been looked at. The uncited count under the registered rule was
known: 58 of 138 claims (49 answerable, 9 partial), and so was the count under
the rule below: 15. **The amendment lowers the uncited-claim rate by
construction.**

**Why.** The answers often put one marker at the end of a paragraph. Under the
registered rule the earlier sentences count as uncited.

**Rule.** A paragraph is one line of the answer (each list item is its own
paragraph). A `[Passage N]` marker covers its own sentence and the sentences
before it in the paragraph, back to, not including, the previous sentence with a
marker. Sentences after the last marker stay uncited. The rule is mechanical:
a marker on a sentence about what is missing also reaches back (this happens for
one claim, `q24-c05`).

**Effect.** 43 claims gain a citation, all of them uncited before. No existing
citation changes.

**Both rules are reported.** `results.md` gives the citation metrics under the
registered rule and under this one.

**LLM labels.** A new isolated subagent judges all 43 changed claims on one
question: do the newly cited passages, alone, support the claim? It is shown
only those passages, and no earlier label. Its answer matters only for claims
first labelled supported: yes makes them `supported_by_cited`, no
`supported_by_other_retrieved`. Supported against not supported stays as first
labelled.

**Owner's labels.** `human_label` is not changed. Claims labelled from now on are
shown with the amended citations. For the claim labelled before the amendment,
if it was labelled supported, one extra question (do the cited passages alone
support it?) is saved separately in `human_amended.csv`. Under the registered
rule, a claim that was uncited there can never count as `supported_by_cited`, so
the registered-rule figures follow exactly from the same labels.

**Unchanged.** The sample, the extracted claims and the binary kappa, supported
against `not_supported`, with its threshold of 0.70.

**Gate.** That binary kappa is the only pre-registered gate. The kappa for
`supported_by_cited` against the rest is secondary and reported as such; as
registered, it decides only whether the citation metrics are described as
validated.

**Judge run for amendment 1 (2026-12-14).** A new Claude Sonnet 5.5 subagent with
the second prompt in `judge_prompt.md`, judging all 43 changed claims in 21
groups. Its shell commands stayed inside its temporary folder. As before, the
harness may have loaded the project brief into its context. Its answers are in
`llm_amended.csv`: **do not open it before the blind pass is finished.**
