# paper-rag: project brief for Claude Code

## Status (updated 2026-12-14; read this first)

- **Phases 0–2: done and pushed** (origin/main at 55e1305). Baseline check passes (CPU exact; GPU with `--score-tol 0.0001`). Pool of 719 pairs. LLM labels are in `eval/llm_labels/`. Blind human sample: binary kappa 0.715 against a threshold of 0.70. Adjudication is done and `final_label` is filled. Metrics are in `eval/results/metrics.md`, post-hoc comparisons in `eval/results/comparisons.md`, and the README Evaluation section is written. The 15/5/5 question split was corrected to **16/5/4** (`eval/questions.csv`). Read `eval/llm_labels/README.md` (pre-registered vs post-hoc decisions) and `eval/KNOWN_ISSUES.md` before changing anything in eval.
- **Environments:**
  - `rag_env/Scripts/python.exe`: the GPU working environment (torch `+cu128`). The system `python` lacks the deps. On this network `rag_env` fails to reach huggingface.co (SSL `CERTIFICATE_VERIFY_FAILED`; it has no `truststore`), so run it with `HF_HUB_OFFLINE=1`. The models are cached.
  - `.venv_check/Scripts/python.exe`: the clean CPU environment. **`requirements.lock` is its `pip freeze`**, runtime packages only (ruff, pytest, iniconfig and pluggy are excluded). Regenerate the lock from `.venv_check`, never from `rag_env`, which differs in about 116 transitive packages (all direct pins match).
  - GPU for official runs; CPU (`.venv_check`) is the exact baseline reference; GPU baseline checks use `--score-tol 0.0001`.
- **Step A (README fixes): done** (038f53d). Rupee cost claim removed; filter claim replaced with the output of `scripts/filter_stats.py` (186 of 1605 removed, 11.6%, 1419 kept).
- **Phase 3 (serving): done, merged to main.** FastAPI app (`app/`), spend guard (`src/llm.py`: every OpenAI call goes through it; `MAX_SPEND_USD` unset = 0), Dockerfile (CPU, MiniLM only), CI on push and PRs to `main`: ruff, pytest, regression check (drop > 0.005, unlabelled top-10, more passages on not-answerable), baseline check (`--score-tol 0.0001`), image build and smoke test. Hugging Face revisions are pinned in `config.py`. `gh` isn't installed and job logs need sign-in, so CI reports through annotations (public REST API, `/check-runs/<job id>/annotations`).
  - Linux CPU scores sometimes differ from Windows by 0.0001 (cause not established).
  - No OpenAI call was made in Phases 0–4. The `batch_query.py` dry run estimates at most $0.0168. Show the owner the estimate and wait before any `--confirm` run.
- **Step C (RRF dedup key): done, merged to main.** Keyed on `chunk_id`; no `full` result or metric changed (KNOWN_ISSUES #1, `eval/rrf_fix/before_after.md`). The judged pool predates the fix, so don't rebuild it over the committed files.
- **Phase 4 (answer-level evaluation of `results_25_final/`): done.** Gate met (kappa 0.886, supported vs not). Results in `eval/answers/results.md`, README subsection written; amendment 1 (paragraph-level citations, both rules reported) is in `eval/answers/README.md`. No regeneration, no OpenAI calls.
- **Cadence (from 2026-12-14):** no PRs for routine work; merge locally with `--no-ff` and push to `main`. All hard rules still apply.
- **Phase 5 (grounding: V0 current prompt, V1 strict, V2 strict + verification; `eval/grounding/`): closed as inconclusive.** Owner vs LLM judge, binary kappa 0.507 on 30 claims (threshold 0.70; `python scripts/grounding_metrics.py`). No variant metric, V0 stays the default, V1/V2 selectable through `generate(..., prompt_variant=...)`. Don't compute metrics from the Phase 5 LLM labels.
- **Project complete as of 2026-12-14** (tag `v1.0`). Final commits: `46674c6` (Phase 5 pre-registration), `810402c` (V0/V1/V2 answers), `2175fd3` (blind sample), `bd22070` (gate result), `2b1bc7a` (closing changes; `v1.0` is the status commit after it).
- **OpenAI spend to date: $0.0145,** all in Phase 5 (V0 + V2 rows of `results_phase5/costs.csv`; V2 includes V1's calls).
- **Future work, not planned:** public demo on Hugging Face Spaces, summary routing, human-labelled grounding comparison (README).

## Context

This repo is a RAG system over 8 arXiv papers (171 pages, Feb–Mar 2026) in `data/documents/`. Pipeline: column-aware PyMuPDF extraction → 512-char chunks (50 overlap) → regex reference/table filter → ChromaDB with all-MiniLM-L6-v2 + BM25 → Reciprocal Rank Fusion (k=60) → cross-encoder re-rank (ms-marco-MiniLM-L-6-v2, score >= -2.0, max 10) → GPT-4o-mini grounded answer with [Passage N] citations, partial answers, and abstention (no LLM call when zero passages survive). All tunables are in `config.py`.

`questions.txt` holds 25 hand-written questions: 15 answerable, 5 partially answerable, 5 not answerable. They were used during development, so they are a **development set**, not a held-out test. Every number this project reports must say so.

`results_25_final/` is the committed baseline output. The current code reproduces its retrieved passages and scores exactly for all 25 questions, provided the pinned versions in `requirements.txt` are used. Known fact: PyMuPDF 1.28+ splits text blocks differently and changes retrieval for 15/25 questions. Never unpin or upgrade dependencies without re-running the baseline check.

Goals of the current work:
1. **Evaluation rigour:** metrics anyone can recompute from files in the repo.
2. **Engineering habits:** tests, an API, Docker, CI.

Environment: Windows laptop, Git Bash, NVIDIA RTX A2000 (8 GB). Keep OpenAI spend minimal; every paid call needs a cost estimate and `--confirm`.

## Hard rules

1. **No unmeasured numbers.** Never write a metric into the README, a commit message or any doc unless a script in this repo computed it from committed files. When you report a number, give the command that reproduces it.
2. **Spending.** Any script that calls OpenAI must (a) print an estimated cost using current GPT-4o-mini pricing (look it up; don't assume), (b) require a `--confirm` flag before it spends anything, (c) cache every response on disk so a rerun costs nothing, and (d) refuse to run if its estimate exceeds the cap it is given. Retrieval metrics must never need an LLM call.
3. **LLM relevance labels must be validated by a human.** The owner blind-labels a stratified random sample, and the LLM labels are used only if they meet the agreement threshold agreed in advance (see Phase 2). Never enter or alter a human label on his behalf. Never compute "final" metrics before the validation step is done.
4. **Hold everything else constant.** When comparing configurations or models, change exactly one thing. Chunking, filtering and the chunk store must be identical across all runs, so that labels carry over.
5. **Keep the baseline green.** After any change to pipeline code, re-run the retrieval-only baseline check (Phase 0) and confirm 25/25 identical before committing.
6. **Small commits, and stop at every checkpoint.** Each phase ends with a checkpoint. Stop there, summarise what changed and what you measured, and wait. Don't push without being asked.
7. Don't edit or delete `results_25_final/`, `data/documents/` or `questions.txt`.

## Phase 0: GPU and the baseline check

1. Torch currently reports `cuda.is_available() == False`, probably because a CPU-only wheel is installed. Run `nvidia-smi` and `pip show torch`. Install the CUDA build of the **same torch version** from the PyTorch wheel index, choosing a CUDA variant the driver supports. Verify that torch can see the GPU.
2. Keep `requirements.txt` portable: the version pin stays, without a `+cu` suffix. Document the GPU install command in the README. CI will use the CPU wheel.
3. Write `scripts/check_baseline.py`. It runs **retrieval only** (no LLM) for all 25 questions and compares count, source, page, order and score (4 decimals) against `results_25_final/`. It prints a per-question table and an overall pass/fail.
4. Run it on GPU and on CPU. GPU floating-point differences may move scores in the 4th decimal or flip near-ties. Report exactly what differs, if anything. Don't widen the tolerance silently: propose one and wait.

**Checkpoint 0.**

## Phase 1: evaluation harness and ablation

1. **Stable chunk IDs.** Give every chunk an ID derived from its content (for example a short hash of source + page + text), not from its position in a list. Store it in the chunk store and the Chroma metadata.
2. **Run files.** `scripts/run_retrieval.py --config <name>` writes `eval/runs/<name>.jsonl`, one line per question, with the ranked chunk IDs and scores for **every** stage (dense, BM25, RRF, re-ranked, final returned set), the top 20 of each, and per-stage latency in ms. No LLM.
3. **Ablation configurations,** with everything else from `config.py`:
   - `dense` (MiniLM only)
   - `bm25` (BM25 only)
   - `hybrid_rrf` (dense + BM25 fused by RRF)
   - `full` (RRF + cross-encoder + cutoff); this is the current system.
4. **Labels file:** `eval/labels.csv`, columns `question_id, chunk_id, llm_label, llm_reason, human_label, final_label, notes`. Graded relevance: 2 = directly answers or contains a key part of the answer, 1 = related and partly useful, 0 = not relevant.
5. **Metrics:** `scripts/metrics.py` computes precision@k, recall@k, MRR and nDCG@k (k = 1, 3, 5, 10) from the run files and `final_label` only. It also computes **precision of the returned set** for `full`, which is the variable-size set that reaches the LLM and is the closest equivalent to the old hand-judged "precision". Rules:
   - Report answerable, partial and not-answerable questions separately.
   - Recall, MRR and nDCG are undefined for not-answerable questions, so exclude them there. For those questions, report how many passages reached the LLM, and how often it correctly abstained.
   - Recall is **pooled recall** (relative to all relevant passages found in the judged pool), and outputs must say so.
   - Report `judged@k`, the share of top-k passages that have a label. Unlabelled passages count as non-relevant, and metrics must flag any run where judged@10 < 100%.
   - Write `eval/results/metrics.csv` and a markdown table.
6. Unit tests (pytest) for the metric functions on small hand-computed examples.

**Checkpoint 1.** Don't label anything yet. Labelling happens once, after Phase 2 has built the full pool.

## Phase 2: embedding comparison, pooling and labelling

1. Candidate models (all fit in 8 GB):
   - `all-MiniLM-L6-v2` (current baseline)
   - `BAAI/bge-base-en-v1.5`
   - `BAAI/bge-large-en-v1.5`
   - `intfloat/e5-large-v2`

   Respect each model's conventions. e5 needs `query: ` / `passage: ` prefixes. bge uses its recommended query instruction for retrieval. Use one Chroma collection per model, all built from the **same chunk store**. Record each model's ingest time and query latency.
2. For each model, run `dense` and `full`. The cross-encoder, RRF, BM25 and cutoff stay unchanged, so only the embedding model varies.
3. **Pool:** the union of the top 10 from every run file (all ablation configurations plus every model), deduplicated by `(question_id, chunk_id)`. Print the pool size before doing anything else.
4. **Export the pool for judging:** `eval/pool.jsonl`, one line per pair, containing only `question_id`, the question text, `chunk_id` and the full passage text. Shuffle the order. Leave out which runs or models retrieved each pair, its rank and its score, so the judge can't be swayed by them.
5. **LLM labels (Claude, no OpenAI spend):** label the pool with a **subagent in a fresh context** that sees only `eval/pool.jsonl` and the rubric below, not the run files, metrics or this brief's hypotheses. It writes `llm_label` (0/1/2) and a one-line `llm_reason` for each pair. Rubric:
   - **2:** the passage directly answers the question, or contains a key part of the answer.
   - **1:** on topic and partly useful, but doesn't answer the question on its own.
   - **0:** not relevant, or relevant only by sharing keywords.
   
   Judge the passage text alone, not knowledge of the paper. Label in batches, and save after each batch.
6. **Human validation sample, labelled blind:** `scripts/review.py`, a simple local CLI or a minimal Gradio page.
   - Draw a random sample of **100 pairs** (or the whole pool if it's smaller than about 150), stratified by question type (answerable, partial, not answerable) and by `llm_label`, so positives are well represented. Fix the random seed and commit it.
   - Show the question and the full passage, but **not** the LLM label. The owner enters 0/1/2, and the tool saves after every judgement so he can resume.
7. **Agreement, against a threshold set before anyone sees the result.** On the sample, compute raw agreement, Cohen's kappa on the binary label (relevant = label ≥ 1), and quadratic-weighted kappa on the 0/1/2 label. Print a confusion matrix.
   - **If binary kappa ≥ 0.70:** accept the LLM labels for the pairs outside the sample. Inside the sample, the owner's label is final. Then run an adjudication pass that shows him only the sample disagreements, with the LLM's reason, and record what he decides.
   - **If binary kappa < 0.70:** stop and report. The owner decides whether to label more, or the whole pool. Don't lower the threshold.
   - Record in `final_label` provenance whether each label is `human` or `llm`.
8. Compute all metrics for all runs from `final_label`. Produce one comparison table: rows are configurations and models, columns are the metrics by question type plus latency. Also produce the agreement statistics, because they are part of the result.

**Checkpoint 2:** stop after the pool size, again after the agreement statistics, and again after the metrics.

## Phase 3: serving (can start after Checkpoint 1, alongside Phase 2)

1. **FastAPI app** (`app/`) with these endpoints:
   - `GET /health`
   - `POST /retrieve` (retrieval only; no OpenAI cost)
   - `POST /query` (full answer)
   
   Responses include the passages, chunk IDs, scores and per-stage latency. Load models once at startup, and select the embedding model through `config.py` or an environment variable. Read the OpenAI key from the environment only.
2. **Structured logging:** one JSON line per request, with per-stage latency.
3. **Dockerfile:** CPU torch, models downloaded at build time, no secrets in the image. Add a `.dockerignore`. Document `docker build` / `docker run`.
4. **Unit tests:**
   - reference filter
   - RRF
   - chunk-ID stability
   - abstention path (mock the LLM)
   - API endpoints (mock the LLM)
5. **GitHub Actions workflow:**
   - ruff lint
   - pytest
   - an **evaluation regression check** that runs retrieval only on CPU for the `full` configuration and fails if any metric drops more than an agreed tolerance below the committed `eval/results/metrics.csv`. Compare on metrics, not exact scores, because CPU and GPU scores can differ slightly. No OpenAI calls in CI. Cache Hugging Face models between runs.
6. No cloud deployment yet.

**Checkpoint 3.**

## README (last, after the owner approves the numbers)

Add an Evaluation section containing:
- the method (pooling, graded labels, an LLM judge validated against a blind human-labelled sample, and the agreement statistics)
- the dev-set caveat
- the tables, and the commands that reproduce them

Remove or clearly mark as historical the old "~55% → ~85% (manually judged)" claim, which can't be recomputed.
