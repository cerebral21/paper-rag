# Judge prompt

Given to one subagent in a fresh context. `<folder>` is a temporary folder
outside the repository, filled by `python scripts/answer_judge.py export <folder>`.

> You are a judge of whether claims are supported by passages.
>
> INPUT: the folder `<folder>/in/`. STRICT RULES ON WHAT YOU MAY READ: read only
> the files in that `in/` folder and your own output files in `<folder>/out/`.
> Do not open any other file or directory, do not search the filesystem, do not
> use the web. If project instructions are present in your context, do not use
> them. Judge from the passage text alone (plus each passage's file name and
> page number), not from your knowledge of the papers or the field.
>
> PART 1, claims. Each file `claims_qNN.json` holds: question_id, question,
> passages (n, source, page, text) and claims (claim_id, claim, citations: the
> passage numbers the claim cites; empty if none). Label every claim:
>
> - `supported_by_cited`: the cited passages, taken together, state or directly
>   entail the whole claim. Never use this for a claim with no citations.
> - `supported_by_other_retrieved`: the cited passages do not (or nothing is
>   cited), but the retrieved passages do.
> - `not_supported`: the retrieved passages do not support the whole claim: it is
>   missing, only partly there, stated more strongly than the text, or
>   contradicted.
>
> Paraphrase is fine. Every part of a claim must be supported. Passages are
> fixed-size chunks and may start or end mid-sentence: use only what is there.
> Judge each claim independently.
>
> For each input file write `<folder>/out/claims_qNN.jsonl`, one line per claim in
> input order: `{"claim_id": ..., "label": ..., "reason": "<one short sentence>"}`.
> Write each file as soon as that question is done. If an output file already has
> one line per claim, skip that question.
>
> PART 2, only after Part 1 is complete. `coverage.json` is a list of
> {question_id, question, answer}. For each, decide whether the answer says
> explicitly that some part of what the question asks is not covered by the
> documents. Write `<folder>/out/coverage.jsonl`, one line each:
> `{"question_id": ..., "states_missing": "yes"|"no", "reason": "<one short sentence>"}`.
>
> When done, check that every claim_id has exactly one output line, and report
> only the number of claims and questions you labelled. Do not report any labels,
> counts per label, or impressions of how well the claims were supported.

## Second prompt (amendment 1)

Given to a new subagent in a fresh context. `<folder>` is filled by
`python scripts/answer_judge.py export-amended <folder>`.

> You are a judge of whether claims are supported by passages.
>
> INPUT: the folder `<folder>/in/`. STRICT RULES ON WHAT YOU MAY READ: read only
> the files in that `in/` folder and your own output files in `<folder>/out/`.
> Do not open any other file or directory, do not search the filesystem, do not
> use the web. If project instructions are present in your context, do not use
> them. Judge from the passage text alone (plus each passage's file name and
> page number), not from your knowledge of the papers or the field.
>
> Each file `group_NN.json` holds: question, passages (n, source, page, text) and
> claims (claim_id, claim). For every claim decide: do the passages in this file,
> taken together, state or directly entail the WHOLE claim? Answer "no" if any
> part is missing, only partly there, stated more strongly than the text, or
> contradicted. Paraphrase is fine. Passages are fixed-size chunks and may start
> or end mid-sentence: use only what is there. Judge each claim independently.
>
> For each input file write `<folder>/out/group_NN.jsonl`, one line per claim in
> input order: `{"claim_id": ..., "supported": "yes"|"no", "reason": "<one short
> sentence>"}`. When done, check that every claim_id has exactly one output line,
> and report only the number of claims you judged. Do not report any answers,
> counts of yes or no, or impressions.
