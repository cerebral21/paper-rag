"""Load the retrieval stack once and serve retrieval / answers as plain dicts.

Used by the API (app/). Retrieval itself is src.retrieval.retrieve_stages, the
same function the baseline check and the evaluation runs use.
"""
import os
import time

from src import retrieval
from src.embeddings import embed_spec, load_vector_store


def passage_dict(rank, doc, score):
    md = doc.metadata
    return {
        "rank": rank,
        "chunk_id": md.get("chunk_id"),
        "source": os.path.basename(str(md.get("source", "")).replace("\\", "/")),
        "page": md.get("page"),
        "score": float(score),
        "text": doc.page_content,
    }


class Pipeline:
    """Vector store, BM25 index and cross-encoder, loaded once at startup."""

    def __init__(self, embed=None):
        self.embed, spec = embed_spec(embed)
        self.embedding_model = spec["model"]
        t0 = time.perf_counter()
        self.vector_store = load_vector_store(embed=self.embed)
        self.n_chunks = self.vector_store._collection.count()
        if self.n_chunks == 0:
            raise RuntimeError(
                f"collection {spec['collection']!r} is empty: run ingest.py "
                f"(and scripts/ingest_model.py --embed {self.embed} for non-default models)")
        retrieval._get_bm25()              # build the BM25 index now, not on first request
        retrieval._get_cross_encoder()     # load the cross-encoder now
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def retrieve(self, question, config_name="full"):
        out = retrieval.retrieve_stages(self.vector_store, question, config_name)
        passages = [passage_dict(i, d, s) for i, (d, s) in enumerate(out["final"], start=1)]
        return {"passages": passages, "latency_ms": out["latency_ms"], "_docs": out["final"]}
