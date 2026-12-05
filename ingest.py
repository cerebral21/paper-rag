import os
import shutil

import src.quiet  # noqa: F401  (must come before HF/LangChain imports)
import config
from src.chunking import load_documents, chunk_fixed_size, filter_reference_chunks
from src.embeddings import create_vector_store
from src.retrieval import save_chunks_for_bm25

def ingest():
    if os.path.exists(config.CHROMA_DIR):
        shutil.rmtree(config.CHROMA_DIR)
    docs = load_documents(config.DOCS_DIR)
    chunks = chunk_fixed_size(docs, chunk_size=config.CHUNK_SIZE,
                              chunk_overlap=config.CHUNK_OVERLAP)
    chunks = filter_reference_chunks(chunks)
    create_vector_store(chunks)
    save_chunks_for_bm25(chunks)
    print("Ingestion complete. Vector store + BM25 index ready.")


if __name__ == "__main__":
    ingest()
