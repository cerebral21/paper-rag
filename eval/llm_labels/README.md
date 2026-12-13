# LLM relevance labels (drafts)

`pass1.jsonl` holds **LLM labels, not final labels**. `final_label` in
`eval/labels.csv` was filled only after the human validation step (CLAUDE.md
Phase 2, steps 6–7); see the result below.

| file | what |
|---|---|
| `pass1.jsonl` | Labels for all 719 pool pairs. Copied into `eval/labels.csv` (`llm_label`, `llm_reason`). |
| `pass2.jsonl` | An independent relabel of 50 pairs, drawn with `random.Random(20261206).sample(<eval/pool.jsonl lines in file order>, 50)`. Used only for LLM-vs-LLM agreement. |

**Judges.** Each pass was done by a separate Claude Code subagent (general-purpose,
Claude Opus 5.5) in a fresh context, run on 2026-12-05/06. Each subagent was given
only a folder of batch files containing `question_id`, question, `chunk_id` and
passage text, copied from `eval/pool.jsonl` (pass 1: 18 batches of 40 in pool
order; pass 2: 2 batches of 25 in sample order), plus the prompt below. It was told
not to read anything else, and did not see run files, metrics, provenance, the
other pass, or the question types. Both subagents reported reading only their
input and output files.

Recompute the statistics with `python scripts/label_stats.py`.

## Prompt (identical for both passes apart from folder paths and batch count)

> You are a relevance judge. Your task is to grade (question, passage) pairs for a retrieval evaluation.
>
> INPUT: the folder `<folder>/in/` contains `batch_01.jsonl ...`. Each line is a JSON object: question_id, question, chunk_id, text (the passage).
>
> STRICT RULES ON WHAT YOU MAY READ:
> - Read ONLY the files in that `in/` folder and your own output files in the `out/` folder next to it.
> - Do not open any other file or directory, do not search the filesystem, do not use the web. You must judge from the passage text alone.
>
> RUBRIC (graded relevance):
> - 2: the passage directly answers the question, or contains a key part of the answer.
> - 1: on topic and partly useful, but doesn't answer the question on its own.
> - 0: not relevant, or relevant only by sharing keywords.
>
> Judge the passage text alone, not your knowledge of the paper or field. A passage that merely mentions the question's terms without informing the answer is 0. Some questions may contain a false premise or ask about something the passages do not cover; judge each passage on whether it actually helps answer the question as asked. Judge each pair independently.
>
> PROCEDURE:
> - Process batches in order. For `batch_NN.jsonl`, write `<folder>/out/batch_NN.jsonl` with exactly one line per input line, in the same order: `{"question_id": ..., "chunk_id": ..., "llm_label": 0|1|2 (integer), "llm_reason": "<one short sentence>"}`.
> - Write each batch's output file as soon as that batch is done (save after every batch). If an output file for a batch already exists and has the same number of lines as its input, skip that batch (resume).
> - Read each input file fully; read the whole passage text for every pair before judging.
> - When all batches are done, check that every out file has the same line count and chunk_ids as its in file, and report: total pairs labelled, and the count of labels 0/1/2. Do not include the labels themselves in your final message.

**Note on the prompt.** Two sentences go beyond the CLAUDE.md rubric: "a passage
that merely mentions the question's terms ... is 0" and the false-premise
sentence. Both restate the rubric's "relevant only by sharing keywords" case.

## Human validation: analysis fixed in advance

These choices were fixed before any human label existed. They are recorded here
so that the validation result cannot have shaped them.

- **Agreement metric and threshold** (from CLAUDE.md): binary Cohen's kappa,
  relevant = label >= 1, threshold 0.70, computed on the blind `human_label`
  (before adjudication) by `scripts/agreement.py`.
- **Sample:** 100 pairs, `scripts/draw_sample.py`, seed 20261207, committed in
  `eval/human_sample.csv` (strata = question type x LLM label).
- **Pool estimate interval, frozen on 2026-12-06 before any human labels
  existed:**
  - Point estimate: sum over strata of pool size x observed disagreement rate.
  - Primary 95% interval: standard stratified-sampling interval, centred on the
    point estimate. The per-stratum variance uses the Agresti-Coull rate
    (k+2)/(n+4) and the finite-population correction (N-n)/(N-1). Variances are
    summed over strata, a normal approximation is used, and the result is
    clipped to [0, pool size].
  - Secondary conservative bound: per-stratum Wilson intervals at confidence
    1 - 0.05/H (Bonferroni over the H randomly sampled strata), summed.
  - In both, fully sampled (census) strata are counted exactly.
  - `scripts/agreement.py` is not to be changed further unless a bug is found.

## Result, and decisions made after seeing it (post-hoc, 2026-12-13)

**Result under the pre-registered rule.** Binary kappa (label >= 1) on the blind
sample is 0.715 >= 0.70, so the threshold is met and the result is accepted. Full
statistics: `eval/results/agreement.md` (`python scripts/agreement.py`).
After adjudication, `python scripts/finalize_labels.py` fills `final_label` and
`label_source` for all pool pairs, and only then is `python scripts/metrics.py`
run.

**The decisions below were made after seeing that result.** They were not part of
the analysis fixed in advance, and they do not change the threshold, the sample or
the agreement statistics.

1. **Primary metrics use binary relevance (label >= 1):** precision@k, pooled
   recall@k, MRR, returned-set precision, and nDCG@k computed with binary gains.
   These are the human-validated results.
2. **Strict (label = 2) metrics and graded-gain nDCG are reported in a separate
   section titled "LLM-graded, not human-validated (strict kappa = 0.000)".** The
   human never assigned 2 in the blind sample.
3. **Every metrics table states the label-error estimate:** about 76 of the 719
   pool pairs would flip between relevant and not relevant (95% interval 27-125).
   Every metrics table also notes that **recall is likely overstated**: the LLM
   missed relevant passages in the `answerable|0` stratum (5 of 28 sampled), and a
   relevant passage labelled 0 is missing from the recall denominator. The
   estimate describes the LLM labels over the whole pool; sampled pairs take the
   owner's decision in `final_label`.

**The 1-vs-2 split is not human-validated.** In the blind pass the owner applied
"2 = complete answer", which is stricter than the rubric's "directly answers the
question, or contains a key part of the answer". In adjudication, the 11 pairs
with LLM = 2 and human = 1 are re-decided under the rubric as written.
Adjudication is not blind (it shows the LLM label and reason), and the agreement
statistics stay those of the blind pass.

## Adjudication result

All disagreements between the blind labels and the LLM labels were adjudicated.
**Adjudication was not blind** (it showed the LLM label and reason), and it mostly
moved toward the LLM. Counts: `eval/results/adjudication.md`
(`python scripts/adjudication_stats.py`).

- Of the 14 relevant-vs-not disagreements, **11 were resolved toward the LLM
  label and 3 toward the blind label**.
- Of the 11 pairs with LLM = 2 and human = 1, **7 were changed to 2** and 4 kept
  at 1.
- As a result, `final_label` differs from the LLM label on relevant-vs-not for
  only 3 of the 719 pool pairs. The primary binary metrics are therefore very
  close to what the LLM labels alone would give. "Human-validated" refers to the
  blind agreement (kappa 0.715), which adjudication does not change.

## Reporting change (2026-12-14)

Decision 3 above asked for the label-error note on every metrics table. It now
appears once at the top of `eval/results/metrics.md`, and the recall-overstatement
note appears only on the answerable tables (the only ones drawn from that
stratum's question type).
