# Known issues

## 1. RRF dedup key merges distinct chunks (open; fix after Phase 2)

`reciprocal_rank_fusion` in `src/retrieval.py` deduplicates passages with
`rrf_key(doc) = hash(text[:200] + source)`. Distinct chunks from the same paper
whose first 200 characters are identical share one key. When dense and BM25 both
return such chunks, RRF adds their reciprocal ranks together and keeps only the
first one it saw.

In the current chunk store (1419 chunks), 2 groups collide. Both are running
page headers that the chunker emitted as separate tiny chunks:

| Text | Paper | Pages | chunk_ids |
|---|---|---|---|
| `F2LLM-v2 Technical Report` | F2LLM-v2.pdf | 9, 13, 18, 19, 20, 21 | bd70455393b319ff, 8fbd63706e444296, 1a66f88ce55f19bf, 6d8b841e76ef3f51, b2fb936352c6459f, b6bb33ef9cfb8737 |
| `Published as a conference paper at ICLR 2026` | equilibrium_computation.pdf | 3, 7, 9 | 427d29a5659eb89f, 6c3adfa565c38a39, ccc0a5d3f5f97707 |

Recompute by grouping
`chunk_store.json` on `content[:200] + source`.

**Effect on the committed runs.** Each run file records every merge in its
`rrf_merged` field (`survivor` = the chunk_id that RRF kept and that appears in
the `rrf`, `reranked` and `final` lists; `merged` = the chunk_ids it absorbed).
In the hybrid_rrf and full runs, merges occur for q13 (one survivor absorbing 5
other header chunks) and q24 (one absorbing 1). In both cases the survivor's
cross-encoder score is below the cut-off, so the passages sent to the LLM are
not affected. The merged survivor's RRF score is inflated, which can affect
`hybrid_rrf` metrics and which candidates reach the re-ranker.

**Why it is not fixed yet.** Fixing it (key on `chunk_id`) changes the pipeline
and could change the baseline. It will be done after Phase 2 as a separate,
measured change: re-run the baseline check and all run files, and report the
metric differences.

**Related.** The tests in `tests/test_rrf.py` pin down the current behaviour
(`test_known_issue_same_text_different_page_is_merged`); that test must change
together with the fix.

## 2. Question-type split differs from the README (documentation)

The README states the 25 questions are 15 answerable, 5 partially answerable
and 5 not answerable. The owner's corpus coverage check (assigned by checking
the PDFs, not from system outputs; recorded in `eval/questions.csv`,
`type_basis` column) gives **16 answerable, 5 partial, 4 not answerable**.
All metrics use `eval/questions.csv`. The README's split must be corrected when
the Evaluation section is rewritten. q22 has a false premise (GBDT is in
unified_LTR, not hybrid LTR); q02, q09 and q19 are borderline (see the `note`
column).

## 3. 512-character chunks often end mid-sentence (open; candidate follow-ups)

Chunks are cut at 512 characters (50 overlap), so a chunk often stops partway
through a sentence. The passage that is retrieved, judged and sent to the LLM can
then be missing the rest of the statement.

Candidate follow-ups, neither started:

| Follow-up | What changes | Cost to the evaluation |
|---|---|---|
| Small-to-big context expansion | Retrieve and re-rank the same chunks, but give the LLM the surrounding text at generation time | Retrieval and relevance labels are unchanged. Answers would change and need their own check. |
| Chunk-size ablation | Chunk size, so the chunk store and chunk_ids | Needs a new round of labelling. |

## 4. results_25_final/ answers were generated with Windows-style paths (documentation)

The LLM prompt names each passage's source file. `results_25_final/` was produced
on Windows, where that path was written `data/documents\<file>.pdf`. The prompt
now writes `data/documents/<file>.pdf` on every platform
(`src/generation.py:prompt_source`), so it is the same on Windows, Linux and in
Docker, but no longer byte-identical to the prompt behind those answers. The
answers have not been regenerated, so whether any of them would change is not
known. Retrieval, scores, relevance labels and the retrieval metrics do not use
the prompt and are unaffected. The committed answers are still what the
answer-level abstention counts in `eval/results/metrics.md` are read from.
