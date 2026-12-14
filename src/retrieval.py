import json
import os
import time
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

import config

# ============================================================
# BM25 INDEX — chunks saved at ingestion; index built once per process
# ============================================================

CHUNK_STORE_PATH = config.CHUNK_STORE_PATH

_bm25_cache = None  # (BM25Okapi, chunk_data), built on first query


def save_chunks_for_bm25(chunks):
    """
    Save chunks to a JSON file during ingestion so BM25 can use them at query time.
    Call this in ingest.py right after filtering.
    """
    chunk_data = []
    for chunk in chunks:
        chunk_data.append({
            "content": chunk.page_content,
            "metadata": chunk.metadata,
        })
    with open(CHUNK_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(chunk_data, f, ensure_ascii=False)
    print(f"Saved {len(chunk_data)} chunks to {CHUNK_STORE_PATH} for BM25")


def _load_chunks_from_store():
    """Load saved chunks from JSON."""
    if not os.path.exists(CHUNK_STORE_PATH):
        raise FileNotFoundError(
            f"{CHUNK_STORE_PATH} not found. Run ingest.py first."
        )
    with open(CHUNK_STORE_PATH, "r", encoding="utf-8") as f:
        chunk_data = json.load(f)
    return chunk_data


def _tokenize(text):
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


# ============================================================
# RETRIEVAL METHODS
# ============================================================

def retrieve_simple(vector_store, query: str, k: int = 5):
    """Basic semantic retrieval — just cosine similarity. (Original method)"""
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def retrieve_semantic(vector_store, query: str, k: int = config.SEMANTIC_K):
    """Semantic search returning top-k results."""
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def _get_bm25():
    """Build the BM25 index once per process and reuse it for every query.

    Previously the index was rebuilt from chunk_store.json on every query.
    Scores are identical; only the repeated work is removed.
    """
    global _bm25_cache
    if _bm25_cache is None:
        chunk_data = _load_chunks_from_store()
        corpus = [_tokenize(c["content"]) for c in chunk_data]
        _bm25_cache = (BM25Okapi(corpus), chunk_data)
    return _bm25_cache


def retrieve_bm25(query: str, k: int = config.BM25_K):
    """
    BM25 keyword search over saved chunks.
    Returns list of (Document, score) tuples.
    """
    bm25, chunk_data = _get_bm25()

    query_tokens = _tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            doc = Document(
                page_content=chunk_data[idx]["content"],
                metadata=chunk_data[idx]["metadata"],
            )
            results.append((doc, float(scores[idx])))

    return results


def rrf_key(doc):
    """Dedup key used by RRF: first 200 chars of text + source.

    Known issue (eval/KNOWN_ISSUES.md): distinct short chunks with identical
    text on different pages share this key and are merged. Kept unchanged so
    results match the baseline.
    """
    return hash(doc.page_content[:200] + str(doc.metadata.get("source", "")))


def reciprocal_rank_fusion(result_lists, k_rrf=config.RRF_K):
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    RRF score for document d = sum over all lists of 1 / (k + rank(d))

    k_rrf is a constant (default 60) that prevents top-ranked documents
    from dominating too heavily.

    Returns a single merged list of (Document, fused_score) sorted by
    fused score descending.
    """
    doc_scores = {}
    doc_objects = {}

    for results in result_lists:
        for rank, (doc, _original_score) in enumerate(results, start=1):
            # Use content + source as a unique key to handle duplicates
            key = rrf_key(doc)

            if key not in doc_scores:
                doc_scores[key] = 0.0
                doc_objects[key] = doc

            doc_scores[key] += 1.0 / (k_rrf + rank)

    # Sort by fused score descending
    sorted_keys = sorted(doc_scores.keys(), key=lambda k: doc_scores[k], reverse=True)

    fused_results = []
    for key in sorted_keys:
        fused_results.append((doc_objects[key], doc_scores[key]))

    return fused_results



_cross_encoder = None

def _get_cross_encoder():
    """Lazy-load the cross-encoder model (loaded once, reused)."""
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL,
                                      revision=config.CROSS_ENCODER_REVISION)
        # Print only on first load
        print("Cross-encoder loaded.")
    return _cross_encoder


def rerank_with_cross_encoder(query: str, results, top_k: int = 5):
    """
    Re-rank results using a cross-encoder that scores query-passage pairs together.

    The cross-encoder reads query + passage as a single input and produces a
    relevance score, which is more accurate than the independent bi-encoder
    embeddings used in semantic search.

    Takes top candidates from retrieval, re-scores them, returns top_k.
    """
    if not results:
        return results

    cross_encoder = _get_cross_encoder()
    pairs = [(query, doc.page_content) for doc, _score in results]
    scores = cross_encoder.predict(pairs)
    scored_results = list(zip([doc for doc, _ in results], scores))

    scored_results.sort(key=lambda x: x[1], reverse=True)

    # Return top_k as (Document, score) tuples
    return [(doc, float(score)) for doc, score in scored_results[:top_k]]


# ============================================================
# MAIN RETRIEVAL FUNCTION — combines everything
# ============================================================

RETRIEVAL_CONFIGS = ("dense", "bm25", "hybrid_rrf", "full")


def retrieve_stages(vector_store, query: str, config_name: str = "full",
                    max_results: int = config.MAX_RESULTS,
                    min_score: float = config.MIN_RERANK_SCORE):
    """
    Run the stages a retrieval configuration needs and return every stage.

    Configurations (everything else comes from config.py):
      dense       semantic search only            final = dense list
      bm25        BM25 only                       final = BM25 list
      hybrid_rrf  dense + BM25 fused by RRF       final = top RERANK_CANDIDATES fused
      full        RRF + cross-encoder + cutoff    final = passages scoring
                  >= min_score, at most max_results (the current system)

    Returns {"stages": {name: [(Document, score), ...]}, "final": [...],
             "latency_ms": {stage: ms, ..., "total": ms}}.
    """
    if config_name not in RETRIEVAL_CONFIGS:
        raise ValueError(f"unknown config {config_name!r}; choose from {RETRIEVAL_CONFIGS}")
    stages, latency = {}, {}
    t_start = time.perf_counter()

    def timed(name, fn):
        t0 = time.perf_counter()
        out = fn()
        latency[name] = (time.perf_counter() - t0) * 1000.0
        stages[name] = out
        return out

    if config_name in ("dense", "hybrid_rrf", "full"):
        semantic_results = timed("dense", lambda: retrieve_semantic(vector_store, query))
    if config_name in ("bm25", "hybrid_rrf", "full"):
        bm25_results = timed("bm25", lambda: retrieve_bm25(query))

    if config_name == "dense":
        final = semantic_results
    elif config_name == "bm25":
        final = bm25_results
    else:
        fused_results = timed("rrf", lambda: reciprocal_rank_fusion(
            [semantic_results, bm25_results]))
        top_candidates = fused_results[:config.RERANK_CANDIDATES]
        if config_name == "hybrid_rrf":
            final = top_candidates
        else:
            reranked = timed("reranked", lambda: rerank_with_cross_encoder(
                query, top_candidates, top_k=config.RERANK_CANDIDATES))
            t0 = time.perf_counter()
            filtered = [(doc, score) for doc, score in reranked if score >= min_score]
            final = filtered[:max_results]
            latency["cutoff"] = (time.perf_counter() - t0) * 1000.0

    latency["total"] = (time.perf_counter() - t_start) * 1000.0
    return {"stages": stages, "final": final, "latency_ms": latency}


def retrieve_hybrid(vector_store, query: str,
                    max_results: int = config.MAX_RESULTS,
                    min_score: float = config.MIN_RERANK_SCORE):
    """
    Full hybrid retrieval pipeline (the "full" configuration):
    1. Semantic search (top SEMANTIC_K candidates)
    2. BM25 keyword search (top BM25_K candidates)
    3. Reciprocal Rank Fusion to merge both lists
    4. Cross-encoder re-ranking of the top RERANK_CANDIDATES fused results
    5. Keep passages scoring >= min_score, at most max_results
    """
    return retrieve_stages(vector_store, query, "full", max_results, min_score)["final"]
