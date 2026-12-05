"""Build the chunk store and the baseline (MiniLM) collection.

Other embedding models get their collections from scripts/ingest_model.py,
which reads the chunk store written here. Only the baseline collection is
dropped and rebuilt; the other collections are left alone.
"""
import os

import src.quiet  # noqa: F401  (must come before HF/LangChain imports)
import config
from src.chunking import build_chunks
from src.embeddings import create_vector_store
from src.retrieval import save_chunks_for_bm25


def ingest():
    if os.path.exists(config.CHROMA_DIR):
        import chromadb
        client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
            client.delete_collection(config.COLLECTION_NAME)
        client.close()
    chunks = build_chunks(config.DOCS_DIR, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    create_vector_store(chunks, embed="minilm")
    save_chunks_for_bm25(chunks)
    print("Ingestion complete. Vector store + BM25 index ready.")


if __name__ == "__main__":
    ingest()
