from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config


def _embedding_model():
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def create_vector_store(chunks, collection_name=config.COLLECTION_NAME):
    """Embed chunks and store them in ChromaDB."""
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=_embedding_model(),
        collection_name=collection_name,
        persist_directory=config.CHROMA_DIR,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB")
    return vector_store


def load_vector_store(collection_name=config.COLLECTION_NAME):
    """Load an existing vector store."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=_embedding_model(),
        persist_directory=config.CHROMA_DIR,
    )
