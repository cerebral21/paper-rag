from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config


def embed_spec(embed=None):
    """Registry entry for an embedding key (default: config.DEFAULT_EMBED)."""
    key = embed or config.DEFAULT_EMBED
    if key not in config.EMBEDDING_MODELS:
        raise ValueError(f"unknown embedding model {key!r}; "
                         f"choose from {list(config.EMBEDDING_MODELS)}")
    return key, config.EMBEDDING_MODELS[key]


def _embedding_model(embed=None):
    key, spec = embed_spec(embed)
    pinned = {"revision": spec["revision"]}
    if key == "minilm":
        # Baseline: loaded exactly as before, so results match results_25_final/.
        return HuggingFaceEmbeddings(model_name=spec["model"], model_kwargs=pinned)
    # Model conventions: query/passage prompts (e5: "query: "/"passage: ",
    # bge: retrieval instruction on queries only) and unit-norm vectors.
    doc_kwargs = {"normalize_embeddings": True}
    if spec["passage_prompt"]:
        doc_kwargs["prompt"] = spec["passage_prompt"]
    query_kwargs = {"normalize_embeddings": True}
    if spec["query_prompt"]:
        query_kwargs["prompt"] = spec["query_prompt"]
    return HuggingFaceEmbeddings(model_name=spec["model"], model_kwargs=pinned,
                                 encode_kwargs=doc_kwargs,
                                 query_encode_kwargs=query_kwargs)


def create_vector_store(chunks, collection_name=None, embed=None):
    """Embed chunks and store them in ChromaDB."""
    key, spec = embed_spec(embed)
    kwargs = {}
    if key != "minilm":
        # The baseline collection keeps Chroma's default (l2); new collections
        # state it explicitly. collection_space() verifies both.
        kwargs["collection_configuration"] = {"hnsw": {"space": config.CHROMA_SPACE}}
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=_embedding_model(key),
        collection_name=collection_name or spec["collection"],
        persist_directory=config.CHROMA_DIR,
        **kwargs,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB")
    return vector_store


def load_vector_store(collection_name=None, embed=None):
    """Load an existing vector store."""
    key, spec = embed_spec(embed)
    return Chroma(
        collection_name=collection_name or spec["collection"],
        embedding_function=_embedding_model(key),
        persist_directory=config.CHROMA_DIR,
    )


def collection_space(vector_store):
    """The HNSW distance metric of a store's Chroma collection."""
    conf = vector_store._collection.configuration or {}
    return (conf.get("hnsw") or {}).get("space")
