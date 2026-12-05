import os
import shutil

import src.quiet  # noqa: F401  (must come before HF/LangChain imports)
import config
from src.chunking import build_chunks
from src.embeddings import create_vector_store
from src.retrieval import save_chunks_for_bm25

def ingest():
    if os.path.exists(config.CHROMA_DIR):
        shutil.rmtree(config.CHROMA_DIR)
    chunks = build_chunks(config.DOCS_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    create_vector_store(chunks)
    save_chunks_for_bm25(chunks)
    print("Ingestion complete. Vector store + BM25 index ready.")


if __name__ == "__main__":
    ingest()
