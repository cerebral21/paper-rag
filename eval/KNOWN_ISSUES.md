# Known issues

## 1. RRF dedup key merged distinct chunks (fixed 2026-12-14)

`reciprocal_rank_fusion` in `src/retrieval.py` deduplicated passages on
`hash(text[:200] + source)`, so distinct chunks of one paper with the same first
200 characters counted as one passage and their reciprocal ranks were added
together. In the chunk store (1419 chunks) 2 groups collided, both running page
headers emitted as separate tiny chunks:

| Text | Paper | Pages |
|---|---|---|
| `F2LLM-v2 Technical Report` | F2LLM-v2.pdf | 9, 13, 18, 19, 20, 21 |
| `Published as a conference paper at ICLR 2026` | equilibrium_computation.pdf | 3, 7, 9 |

**Fix.** The key is now `chunk_id` (source, page, text). `rrf_merged` in new run
files is therefore empty.

**Measured effect** (development set; `eval/rrf_fix/before_after.md`):

- Final lists changed for 2 questions (q13, q24), in `hybrid_rrf` only. In
  `full`, with any of the four embedding models, no question's passages changed,
  although the RRF order of q13 and q24 did with MiniLM.
- The baseline check against `results_25_final/` still passes 25/25.
- `hybrid_rrf`: answerable metrics are unchanged. On the 5 partial questions some
  went up, for example nDCG@5 0.617 to 0.673 and P@1 0.600 to 0.800 (one
  question: q13, where a page header labelled 0 had been ranked first).
- `full`: every metric is unchanged. The `full` against `hybrid_rrf` comparison on
  answerable questions is unchanged.
- No new passage needed a label.

Reproduce with `python scripts/diff_runs.py eval/rrf_fix/before eval/runs` and
`python scripts/before_after.py`. The other three `full` runs were re-run into
`eval/rrf_fix/runs/` to check them; their committed run files are unchanged.

**The pool predates the fix.** `eval/pool.jsonl` and `eval/pool_provenance.json`
were built from the old `hybrid_rrf` and `full` runs (kept in
`eval/rrf_fix/before/`). Two header pairs in the 719 are no longer in the top 10
of any current run, so do not rebuild the pool over the committed files.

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
