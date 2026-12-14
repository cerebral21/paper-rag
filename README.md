# Technical Document Q&A with RAG

A retrieval-augmented generation (RAG) system for answering questions over technical research papers. It ingests PDFs, retrieves passages with a hybrid search pipeline (semantic + BM25, fused and re-ranked), and generates answers that cite their source passages, give partial answers when coverage is incomplete, and abstain when the corpus has no relevant passage.

I built it to study RAG design decisions one at a time (PDF extraction, chunking, retrieval, grounding) and to measure each change on a fixed question set instead of judging by feel.

**Measured results** (16 answerable questions of a 25-question **development set**):

| Retrieval | P@1 | MRR@10 | nDCG@5 |
|---|---|---|---|
| Dense (MiniLM) only | 0.750 | 0.835 | 0.574 |
| Current system: hybrid + cross-encoder + cutoff | 0.938 | 0.958 | 0.728 |

Method, limits and reproduction commands are under [Evaluation](#evaluation).

---

## How it works

```
PDFs --> column-aware extraction (PyMuPDF)
     --> 512-char chunks, 50 overlap
     --> reference/noise filter
     --> ChromaDB (vectors) + JSON store (for BM25)

Query --> semantic top 20 (all-MiniLM-L6-v2) --\
                                                 >-- RRF (k=60) --> cross-encoder re-rank (top 20)
      --> BM25 top 20 (rank_bm25) --------------/                       |
                                                                         v
                                              score cutoff (>= -2.0), at most 10 passages
                                                                         |
                                                                         v
                                        GPT-4o-mini: grounded answer with [Passage N] citations,
                                        partial answer, or abstention (no LLM call if 0 passages)
```

## Design decisions and what each one fixed

### PDF extraction: column-aware (PyMuPDF)

Standard PDF loaders read straight across a two-column page, interleaving the left and right columns and producing garbled chunks. This system reads text blocks with their x/y coordinates, classifies each as left, right or full-width, detects two-column pages (both columns need more than 100 characters), and rebuilds reading order: full-width blocks at their vertical position, then the left column, then the right.

Effect: it fixed chunks like "Matryoshka Representation Learning" being cut to "tion Learning" at a column boundary, and gave cleaner chunk text on every two-column paper.

### Chunking: fixed size

`RecursiveCharacterTextSplitter` with 512-character chunks and 50 characters of overlap, preferring paragraph, line, sentence and word boundaries in that order. Uniform chunks give consistent embeddings, at the cost of sometimes splitting a logical unit. A paragraph-based `chunk_semantic` function exists in the code but has not been evaluated against it.

### Reference and noise filtering

A set of regex heuristics removes bibliography and table chunks before embedding: reference headers, URL density, numbered and author-year citations, DOI/arXiv density, dataset tables, conference-proceedings blocks and similar patterns. On the committed corpus it removes **186 of 1605 chunks (11.6%)**, leaving the 1419 that are indexed, with the most removed from F2LLM-v2 (102 of 344); reproduce with `python scripts/filter_stats.py` (no API key). It is meant to keep reference lists and benchmark tables out of retrieval. It is a preprocessing step, not a retrieval fix, and its false-positive rate (genuine content dropped) has not been measured.

### Retrieval: three iterations

1. **Semantic search only.** Cosine similarity over MiniLM embeddings. It failed when different papers shared vocabulary but not topic: "graph" in knowledge-graph clustering matched "graph" in SQL query optimization. Precision about 55% (historical, hand-judged, [not reproducible](#historical-hand-judged-figures-not-reproducible)).
2. **Add BM25 and Reciprocal Rank Fusion (k=60).** A second, keyword-based ranking helped exact-terminology queries but did not resolve the vocabulary-overlap problem. I did not measure precision for this stage on its own; it was evaluated together with iteration 3.
3. **Add cross-encoder re-ranking** (`ms-marco-MiniLM-L-6-v2`). Reading the query and passage together separates topical relevance from surface similarity. Together with iteration 2 this raised precision to about 85% (historical, hand-judged, not reproducible). Because the two were measured together, the numbers do not show how much each contributed; the cross-encoder is what fixed the "graph" mismatch above.

A final cutoff (cross-encoder score of at least -2.0) lets the number of passages vary from 0 to 10 with how well the corpus covers the question, instead of always returning a fixed count. In the final run, 3 of the 25 questions returned no passages and the system abstained; the average was 5.5 passages per query.

### Generation: grounding, partial answers, abstention

The prompt requires citations as `[Passage N]`, tells the model to answer only what the passages support and to state what is missing, and forbids filling gaps from general knowledge. In early runs, without the partial-coverage instruction, the model tended either to refuse entirely or to fill gaps from its own knowledge. If retrieval returns no passages, the code skips the LLM call and returns a fixed "no relevant passages" message, so the model cannot answer from its own knowledge when the corpus has no coverage.

---

## Evaluation

All questions here are a **development set**: the 25 questions were used to tune the system. None of these numbers is a held-out result.

### Corpus and questions

8 research papers (171 pages, committed in `data/documents/`) on learning to rank, multilingual embeddings, LLM refusal behavior, agent memory systems and cross-store query optimization. They are arXiv papers from February and March 2026, which post-date GPT-4o-mini's training data, so a correct answer has to come from retrieval rather than memorization. The corpus deliberately mixes adjacent topics to test retrieval under vocabulary overlap.

25 hand-written questions (`questions.txt`): **16 answerable, 5 partially answerable, 4 not answerable**, assigned by checking the PDFs and recorded in `eval/questions.csv`. (Earlier versions of this README said 15 / 5 / 5.)

### Method

1. **Pooling.** 10 retrieval runs (dense, BM25, hybrid, full pipeline, and dense and full again with three other embedding models). The top 10 of every run were merged and de-duplicated into 719 (question, passage) pairs. The judge sees the pool shuffled, with no run, rank or score.
2. **LLM judge.** A Claude subagent in a fresh context labelled every pair from the question and passage text alone: 2 = directly answers or contains a key part of the answer, 1 = related and partly useful, 0 = not relevant. Prompt and labels: [eval/llm_labels/](eval/llm_labels/README.md).
3. **Blind human validation.** I labelled 100 pairs, stratified by question type and LLM label, without seeing the LLM's labels. On relevant versus not relevant, Cohen's kappa was **0.715**, against a threshold of 0.70 fixed before any human label existed ([agreement.md](eval/results/agreement.md)).
4. **Adjudication.** I then reviewed all 25 disagreements with the LLM's label and reason visible, so this step was **not blind**. Of 14 relevant-versus-not disagreements, 11 went to the LLM's label and 3 stayed with mine. Of 11 pairs where the LLM said 2 and I said 1, 7 became 2. The final labels differ from the LLM's on relevance for only 3 of the 719 pairs, so the evidence for them is the blind kappa, not the number of corrections ([adjudication.md](eval/results/adjudication.md)).
5. **Label error.** An estimated **76 of 719** LLM labels would flip between relevant and not relevant under human review (95% CI 27-125). The final labels carry less error than this, because the sampled pairs carry my decision.

The primary metrics count a passage as relevant if its label is 1 or 2.

### Results: answerable questions (n = 16)

| run | what it is | P@1 | MRR@10 | nDCG@5 | returned-set precision | median ms |
|---|---|---|---|---|---|---|
| `dense` | MiniLM only | 0.750 | 0.835 | 0.574 | – | 7.7 |
| `bm25` | BM25 only | 0.688 | 0.766 | 0.623 | – | 2.1 |
| `hybrid_rrf` | dense + BM25, fused | 0.750 | 0.833 | 0.642 | – | 13.5 |
| `full` | + cross-encoder + cutoff (**current system**) | 0.938 | 0.958 | 0.728 | 0.730 | 46.8 |
| `dense__e5-large` | e5-large only | 0.938 | 0.958 | 0.744 | – | 20.4 |
| `full__e5-large` | current system with e5-large | 0.938 | 0.958 | 0.779 | 0.743 | 62.5 |

Returned-set precision is the precision of the variable-size set that actually reaches the LLM. Latency is retrieval only, on an RTX A2000 laptop GPU; `hybrid_rrf` and `full` were timed in a later session than the other rows, so compare latencies loosely. Partial and not-answerable questions, recall, other cut-offs, bge-base and bge-large, and the strict-relevance tables are in [eval/results/metrics.md](eval/results/metrics.md).

### Findings

The paired comparisons below were chosen **after** seeing the metrics, are not corrected for multiple comparisons, and are in [eval/results/comparisons.md](eval/results/comparisons.md).

**Re-ranking helps at the top of the list.** `full` against `hybrid_rrf`: nDCG@5 0.728 vs 0.642 (+0.087, 95% CI +0.022 to +0.155; better on 10 questions, tied on 5, worse on 1; sign test p = 0.012).

**A better embedding model matters much less once the re-ranker is there.**

| e5-large instead of MiniLM | nDCG@5 difference | 95% CI | wins / ties / losses | sign test p |
|---|---|---|---|---|
| dense retrieval alone | +0.170 | +0.093 to +0.249 | 11 / 3 / 2 | 0.022 |
| inside the full pipeline | +0.050 | +0.011 to +0.098 | 4 / 12 / 0 | 0.125 |

Inside the full pipeline the gain comes from 4 of 16 questions, and returned-set precision shows no clear change (+0.013, 95% CI -0.016 to +0.048). The bootstrap interval is optimistic with that many ties. **MiniLM therefore stays the default**; e5-large also had the higher median retrieval latency in the full pipeline (62.5 against 46.8 ms, timed in different sessions). To try it (after `python ingest.py`):

```bash
python scripts/ingest_model.py --embed e5-large     # add --device cpu without a GPU
EMBED_MODEL=e5-large python main.py
```

**Fixing the RRF dedup key did not change the current system.** RRF used to merge distinct chunks with identical text (running page headers); after keying on the chunk ID, no `full` result or metric moved, and `hybrid_rrf` improved only on partial questions (nDCG@5 0.617 to 0.673, n = 5; [before and after](eval/rrf_fix/before_after.md)).

**Abstention on not-answerable questions.** For 3 of the 4, no passage passed the cutoff, so no LLM call was made. In the committed answers (`results_25_final/`) all 4 abstain. No answerable or partial question ended in an abstention.

**Reproducibility depends on the PDF library version.** With PyMuPDF 1.28.0 or 1.28.2 instead of the pinned 1.27.2.2, the same code produces 1417 chunks instead of 1419 and **different retrieved results for 15 of the 25 questions**. The pinned version, run the same way as a control, changes none. This is why the dependencies are pinned and a baseline check exists.

### Answer level: are the claims backed by the retrieved passages?

The 21 committed answers that did not abstain (`results_25_final/`, GPT-4o-mini) were split into 138 factual claims. Each claim is **supported by the cited passage**, **supported by another retrieved passage**, or **not supported**, judged from the retrieved passages alone. This measures grounding, not whether an answer is correct or complete. Definitions and threshold were registered before any labelling ([eval/answers/README.md](eval/answers/README.md)); full tables are in [eval/answers/results.md](eval/answers/results.md).

A Claude subagent in a fresh context labelled every claim, and I labelled a stratified sample of 40 blind. On supported against not supported, Cohen's kappa was **0.886** (raw agreement 0.950), against a threshold of 0.70. My label is final for those 40; the other 98 are the LLM's. In the sample, the only two supported-versus-not disagreements were claims the LLM rejected and I accepted, so the claim support rate may be slightly low.

| | answerable (16 answers) | partial (5 answers) | both |
|---|---|---|---|
| claims | 107 | 31 | 138 |
| claim support rate | 0.860 | 0.742 | 0.833 |
| citation precision | 0.826 | 0.742 | 0.805 |
| uncited-claim rate | 0.140 | 0.000 | 0.109 |
| fully grounded answers | 3 of 16 | 1 of 5 | 4 of 21 |

- **About one claim in six is not backed by any retrieved passage,** although the prompt forbids adding information the passages do not support.
- **A false premise was accepted.** One question asks how the hybrid LTR architecture uses GBDT; GBDT is in the unified LTR paper, not that one. The answer states that the hybrid architecture uses it.
- **Abstention:** all 4 not-answerable questions abstained, and none of the 21 others did. 4 of the 5 partial answers say what is missing.

**The citation rows depend on a rule changed after registration.** As registered, a `[Passage N]` marker covered only its own sentence. Before any metric was computed, I amended it so a marker also covers the earlier sentences of its paragraph, which lowers the uncited rate by construction. The table uses the amended rule; under the registered one, citation precision is 0.787, the uncited-claim rate 0.420, and 2 of 21 answers are fully grounded. Claim support is the same under both. The secondary kappa, on "supported by the cited passage" against the rest, was 0.797 (amended) and 0.944 (registered).

Limits: 40 human-labelled claims from one person, with claims from the same answer not independent; the claims were extracted by a Claude session that had worked on the retrieval system; and these are development-set questions.

### Limits

- **Development set.** The 25 questions were used to tune the system, including the cross-encoder cutoff.
- **Small.** 16 answerable, 5 partial and 4 not-answerable questions. One answerable question moves P@1 by 0.0625.
- **Pooled recall.** Recall is relative to relevant passages found in the judged pool, not the whole corpus, and is likely overstated because the LLM judge missed some relevant passages.
- **Only relevant-versus-not is validated.** The 1-versus-2 distinction is not (strict kappa 0.000), so strict and graded-gain figures are reported separately and should not be quoted.
- **One human judge**, me, with no second annotator.
- **The retrieval metrics say nothing about the answers,** and the answer-level figures above measure grounding only. Neither says whether an answer is correct.

### Reproducing the numbers

The label and metric scripts read committed files and need no API key.

```bash
pip install -r requirements.txt -r requirements-dev.txt
python scripts/label_stats.py          # LLM labels: counts and LLM-vs-LLM agreement
python scripts/agreement.py            # blind human vs LLM: kappa, label-error estimate
python scripts/adjudication_stats.py   # adjudication counts
python scripts/metrics.py              # all metrics, latency and abstention tables
python scripts/compare.py              # paired comparisons, bootstrap and sign test
python scripts/answer_metrics.py       # answer-level agreement and metrics
python scripts/check_pymupdf.py --version 1.28.0   # PyMuPDF effect (needs cached models)
python scripts/filter_stats.py         # chunks removed by the reference/table filter
python scripts/check_baseline.py --device cpu      # retrieval matches results_25_final/ (run ingest.py first)
```

To regenerate the retrieval runs themselves (this overwrites `eval/runs/`, and latencies will differ):

```bash
python ingest.py
for m in bge-base bge-large e5-large; do python scripts/ingest_model.py --embed $m; done
python scripts/run_retrieval.py --config all
for m in bge-base bge-large e5-large; do
  for c in dense full; do python scripts/run_retrieval.py --config $c --embed $m; done
done
python scripts/build_pool.py      # overwrites the judged pool; see eval/KNOWN_ISSUES.md issue 1
```

Add `--device cpu` to the `ingest_model.py` and `run_retrieval.py` commands without a GPU.

### Historical: hand-judged figures (not reproducible)

> The figures in this subsection were judged by hand during development, without saved per-passage labels. **They cannot be recomputed from this repo** and are superseded by the results above. They are kept as a record of how the project developed. The question split quoted then (15 / 5 / 5) has since been corrected to 16 / 5 / 4.

Headline figures as first reported (25 questions, manually judged):

| Metric | Result |
|---|---|
| Retrieval precision, semantic search only | ~55% |
| Retrieval precision, hybrid retrieval + cross-encoder re-ranking | ~85% |
| Answers with unsupported claims (final configuration) | 0 of 25 (manually checked against the retrieved passages) |

#### Retrieval precision

Precision is an informal, manual measure: for each question I read the retrieved results and judged whether they were relevant to it. I did not record per-passage labels or script the calculation, so the figures are approximate (hence "~") and cannot be recomputed from this repo.

| Run | Retrieval | Precision |
|---|---|---|
| 1 | Semantic search only | ~55% |
| 2 | + Reference filter | ~55% |
| 3 | + BM25 and RRF + cross-encoder re-ranking | ~85% |

The reference filter cleaned the text but did not change precision. BM25 + RRF and the cross-encoder were evaluated together in run 3, so there is no separate number for BM25 + RRF alone. Adding the score cutoff and the 10-passage limit afterwards left the figure at ~85%.

#### Final configuration: answer outcomes (25 questions, manually judged)

| Outcome | Count |
|---|---|
| Correct full answer | 10 |
| Correct partial answer (states what the corpus does not cover) | 11 |
| Correct refusal (question not answerable from the corpus) | 4 |
| Incorrect refusal | 0 |
| Unsupported or hallucinated claim | 0 |
| Average passages per query | 5.5 |

Raw outputs for every question are in `results_25_final/`.

#### Groundedness check

I read each of the 25 answers against its retrieved passages and flagged any claim the passages did not support; none were found. This measures **groundedness**, meaning the model stayed within the context it was given. It does not measure **correctness**: an answer can be faithful to the retrieved text and still be wrong if the retrieved text was only partly relevant (precision is about 85%, not 100%).

#### What the evaluation does and does not show

- The 25 questions were also used to guide development, so they are a development set, not a held-out test. The numbers show the effect of each change on this corpus, not performance on unseen questions.
- 25 questions is a sanity check, not statistical evidence. A single question moves a percentage by 4 points.
- Judgments were made by one person (me), with no second annotator.
- Precision was judged by hand without saved labels (see above), and the outputs of the earlier stages were not kept, so only the final configuration can be inspected in this repo.

---

## Project structure

```
config.py            All tunable settings (models, k values, thresholds, paths)
ingest.py            Build the vector store and BM25 chunk store (run once)
batch_query.py       Answer every question in questions.txt, save to results/ (cost-capped)
main.py              Interactive single-question mode (cost-capped)
app/                 FastAPI service: /health, /retrieve, /query; JSON request logs
questions.txt        The 25 evaluation questions
requirements.txt     Python dependencies
results_25_final/    Outputs of the final configuration (one file per question)
data/documents/      The PDF corpus
scripts/             Evaluation: runs, pooling, labelling, metrics, comparisons,
                     and check_baseline.py (retrieval-only regression check)
eval/                Run files, pool, labels and results
tests/               Unit tests (pytest)
src/
  chunking.py        Column-aware loading, chunking, reference filtering
  embeddings.py      ChromaDB vector store
  retrieval.py       Hybrid retrieval (semantic + BM25 + RRF + cross-encoder)
  generation.py      Grounded answer generation (abstains with no LLM call if no passage passes)
  llm.py             OpenAI guard: cost estimate, disk cache, spend ledger, hard cap
  pipeline.py        Loads the retrieval stack once for the API
  quiet.py           Silences noisy third-party logging
```

All model names, candidate counts, the RRF constant, the re-ranking cutoff and chunk sizes live in `config.py`, and the embedding model can be selected with the `EMBED_MODEL` environment variable (see [Findings](#findings)).

## Setup

Requires Python 3.10+ and an OpenAI API key for answer generation (retrieval and all evaluation metrics need no key).

```bash
git clone https://github.com/cerebral21/paper-rag.git
cd paper-rag
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

pip install -r requirements.txt     # or requirements.lock for the exact environment (see below)

echo "OPENAI_API_KEY=your-key-here" > .env     # never commit this file

python ingest.py          # step 1: build the indexes
python batch_query.py                        # step 2a: dry run, prints the cost estimate, sends nothing
python batch_query.py --confirm --cap 0.05   # answer all questions, spending at most $0.05 (writes results/)
python main.py                               # step 2b: interactive; add --confirm --cap <USD> for paid answers
```

`requirements.txt` pins the direct dependencies. `requirements.lock` is the `pip freeze` of the exact CPU environment (Windows, Python 3.12.7) that reproduced `results_25_final/` with the baseline check below, including every transitive package. On the Linux CI runner (Ubuntu 24.04, Python 3.12.7) the same packages give the same chunk count and the same passages in the same order; Linux CPU scores can differ from Windows CPU scores by 0.0001, and do not always: `python scripts/check_baseline.py --device cpu` there matched exactly on 22 of 25 questions in one [CI run](https://github.com/cerebral21/paper-rag/actions/runs/49256664641) (four scores off by 0.0001 in the other three), and on all 25 in a [later one](https://github.com/cerebral21/paper-rag/actions/runs/49265721962). The cause has not been established. CI therefore runs it with `--score-tol 0.0001`.

The Hugging Face models are pinned to commit hashes in `config.py`, used by ingest, retrieval and the Docker build.

### GPU (optional)

`requirements.txt` pins `torch==2.10.0` without a CUDA suffix, so a plain install gets the CPU wheel (this is what CI uses). To use an NVIDIA GPU, replace it with the CUDA build of the same version after installing the requirements:

```bash
pip install --force-reinstall --no-deps torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`--force-reinstall` is needed because the CPU wheel already satisfies `==2.10.0`; `--no-deps` leaves every other pinned package untouched. Pick `cu126` or `cu130` instead if your driver calls for it (`nvidia-smi` shows the highest CUDA version the driver supports).

### Baseline check

`results_25_final/` is the reference output. This check re-runs **retrieval only** (no OpenAI call) for all 25 questions and compares passage count, source, page, order and score (4 decimals, exact) against it:

```bash
python scripts/check_baseline.py --device cpu                         # exact reference check
python scripts/check_baseline.py --device cuda --score-tol 0.0001     # same check on the GPU
python scripts/check_baseline.py --device cuda --score-tol 0.0001 --reingest   # also re-embed the corpus on the GPU (temp index)
```

It prints a per-question table and exits non-zero on any difference. The CPU run on Windows is the exact reference (for Linux see [Setup](#setup)). GPU floating point can move a score by one unit in the 4th decimal, so GPU runs allow `--score-tol 0.0001` on scores only; passage count, source, page, order and text must still match exactly. Exact matches require the pinned versions in `requirements.txt`.

The answers in `results_25_final/` were generated with Windows-style source paths in the LLM prompt. The prompt now uses forward slashes on every platform, so it differs from theirs in those paths (see [eval/KNOWN_ISSUES.md](eval/KNOWN_ISSUES.md), issue 4).

## API

A FastAPI service over the same pipeline. Models load once at startup.

```bash
uvicorn app.main:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/retrieve -H "Content-Type: application/json" -d '{"question": "What is LambdaMART?"}'
curl -X POST localhost:8000/query    -H "Content-Type: application/json" -d '{"question": "What is LambdaMART?"}'
```

| endpoint | what it does | OpenAI cost |
|---|---|---|
| `GET /health` | embedding model, chunk count, spend cap and remaining budget | none |
| `POST /retrieve` | ranked passages with chunk IDs, scores and per-stage latency; `config` = `dense`, `bm25`, `hybrid_rrf` or `full` (default) | none |
| `POST /query` | `full` retrieval plus a grounded answer, with `abstained`, `cached`, `llm_called` and `cost_usd` | capped |

Configuration is by environment variable only (`.env` is not read by the API):

- `OPENAI_API_KEY`: needed for uncached answers; without it `/query` returns 503 for them.
- `MAX_SPEND_USD`: lifetime cap on OpenAI spend, counted from the ledger in `LLM_CACHE_DIR/spend.jsonl`. **Unset means 0**: `/query` then serves only cached answers and abstentions, and returns 402 for anything that would cost money. A call is refused before it is sent if spend so far plus its estimate would exceed the cap. The estimate is an upper bound: exact prompt tokens plus the full `LLM_MAX_TOKENS` (1024) output.
- `LLM_CACHE_DIR` (default `./.llm_cache`): answer cache and spend ledger. A repeated question with the same retrieved passages is answered from the cache at no cost.
- `EMBED_MODEL`: `minilm` (default) or `e5-large` (after `python scripts/ingest_model.py --embed e5-large`).

Each request writes one JSON line to stdout: request ID, path, status, duration, per-stage latency, number of passages, and for `/query` whether it abstained, was cached or was refused, and its cost. The question text is not logged.

Prices used for estimates are in `config.py` (GPT-4o-mini, $0.15 per 1M input and $0.60 per 1M output tokens, checked 2026-12-14 on OpenAI's pricing page).

## Docker

A CPU image of the API, with both models and the MiniLM index built in, so it serves retrieval without network access. It runs as a non-root user and has a `HEALTHCHECK` on `/health`.

```bash
docker build -t paper-rag .
docker run --rm -p 8000:8000 paper-rag                  # /query refuses anything that costs money
docker run --rm -p 8000:8000 -e OPENAI_API_KEY -e MAX_SPEND_USD=0.05 \
  -v paper-rag-cache:/app/.llm_cache paper-rag          # paid answers, capped
```

The image holds no key and does not set `MAX_SPEND_USD`, so the cap is 0 unless you pass one. The volume keeps the answer cache and spend ledger; without it, both (and therefore the lifetime cap) reset when the container is removed. The image contains the MiniLM index only, so `EMBED_MODEL=e5-large` is for local runs.

## Continuous integration

On every push and pull request to `main`, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs, with no OpenAI key and no paid calls:

- `ruff check .` and `pytest`;
- the **baseline check** on CPU (`python scripts/check_baseline.py --device cpu --score-tol 0.0001`): passage count, membership, order, source, page and text must match `results_25_final/` exactly, scores to within 0.0001;
- the **retrieval regression check** on CPU (`python ingest.py && python scripts/check_regression.py`). It fails if any human-validated `full` metric on answerable or partial questions drops by more than 0.005 below `eval/results/metrics.csv`, if any top-10 passage has no label, or if a not-answerable question sends more passages to the LLM than before;
- a build of the Docker image, then a test from inside the container with no network: `/health`, `/retrieve`, and `/query` refused at the zero cap.

## Tech stack

PyMuPDF, LangChain text splitters, ChromaDB, FastAPI, `all-MiniLM-L6-v2` embeddings, `rank_bm25`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, GPT-4o-mini.

## Limitations and next steps

- **No held-out question set.** Write a fresh set of questions, fixed before any further tuning, and report results on it separately.
- **Second annotator.** Relevance was validated by one person.
- **BM25 tokenization** is plain lowercase whitespace splitting, with no punctuation handling or stemming.
- **Latency:** the cross-encoder is the slowest retrieval stage (see the table under [Evaluation](#evaluation)); CPU latency has not been measured.
- **Chunking comparison:** evaluate semantic (paragraph) chunking against fixed-size on the same question set.
- **Single-turn only:** no conversation history or follow-up handling.
- **Corpus-dependent:** the system abstains when coverage is absent but cannot point users to external sources.
