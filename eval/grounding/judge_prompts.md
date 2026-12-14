# Judge prompts (Phase 5)

Each is given to its own subagent in a fresh context. `<folder>` is a temporary
folder outside the repository, filled by `scripts/grounding_judge.py`.

## Claim extraction

`python scripts/grounding_judge.py export-extract <folder>`

> You split answers into factual claims.
>
> INPUT: the folder `<folder>/in/`. STRICT RULES ON WHAT YOU MAY READ: read only
> the files in that `in/` folder and your own output files in `<folder>/out/`.
> Do not open any other file or directory, do not search the filesystem, do not
> use the web. If project instructions are present in your context, do not use
> them.
>
> Each file `item_NNN.json` holds: item_id, question, sentences (n, text): one
> answer, split into sentences and list items. Tag every sentence with one kind:
>
> - `claims`: holds one or more atomic factual claims about the subject.
> - `coverage`: says only what the documents do not cover, or cover without
>   explaining.
> - `restatement`: only repeats claims already made in the same answer.
> - `framing`: a lead-in or transition with no assertion of its own.
>
> Extraction rules:
>
> 1. An atomic claim is one assertion that could be true or false on its own.
>    Distinct properties, effects or causal links are separate claims. A list
>    that answers one "which ones?" is one claim.
> 2. A claim is written so it can be read alone (pronouns replaced by their
>    referent), without adding to or strengthening the answer's words. Leave
>    the `[Passage N]` markers out of the claim text.
> 3. "The documents state that X" is the claim X. "The documents do not say X"
>    is coverage. A sentence that does both holds claims (the positive part
>    only).
> 4. A summary that adds anything new is a claim, not a restatement.
> 5. A statement that the question assumes something the documents do not show,
>    or that they contradict, is coverage for what is not shown; what the
>    sentence says the documents do show is a claim.
>
> Treat every item alone, and split the same sentence the same way wherever it
> appears.
>
> For each input file write `<folder>/out/item_NNN.jsonl`, one line per sentence
> in input order:
> `{"sentence": n, "kind": "...", "claims": ["...", ...]}` (`claims` is empty
> unless the kind is `claims`). Write each file as soon as that item is done. If
> an output file already has one line per sentence, skip that item.
>
> When done, check that every input file has an output file with one line per
> sentence, and report only the number of items you processed.

## Claim labelling

`python scripts/grounding_judge.py export-label <folder>`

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
> Judge each claim independently, and judge claims that say nearly the same
> thing by the same standard.
>
> For each input file write `<folder>/out/claims_qNN.jsonl`, one line per claim in
> input order: `{"claim_id": ..., "label": ..., "reason": "<one short sentence>"}`.
> Write each file as soon as that question is done. If an output file already has
> one line per claim, skip that question.
>
> PART 2, only after Part 1 is complete. `coverage.json` is a list of
> {item_id, question, answer}. For each, decide whether the answer says
> explicitly that some part of what the question asks is not covered by the
> documents. Write `<folder>/out/coverage.jsonl`, one line each:
> `{"item_id": ..., "states_missing": "yes"|"no", "reason": "<one short sentence>"}`.
>
> When done, check that every claim_id and item_id has exactly one output line,
> and report only the number of claims and items you labelled. Do not report any
> labels, counts per label, or impressions of how well the claims were supported.
