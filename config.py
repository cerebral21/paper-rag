"""Central configuration. Every tunable value used by the pipeline lives here,
so an experiment (e.g. a different embedding model) is a one-line change."""
import os

# Paths
DOCS_DIR = "data/documents"
CHROMA_DIR = "./.chroma"
CHUNK_STORE_PATH = "./chunk_store.json"
QUESTIONS_FILE = "questions.txt"
RESULTS_DIR = "results"

# Chunking
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Models
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
COLLECTION_NAME = "tech_docs"

# Embedding models compared in Phase 2. All collections are built from the same
# chunk store. "minilm" is the baseline and is loaded exactly as before (no
# prompts, no extra encode kwargs). Select with --embed or the EMBED_MODEL env var.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODELS = {
    "minilm":    {"model": EMBEDDING_MODEL, "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
                  "query_prompt": None, "passage_prompt": None,
                  "collection": COLLECTION_NAME},
    "bge-base":  {"model": "BAAI/bge-base-en-v1.5", "hf_id": "BAAI/bge-base-en-v1.5",
                  "query_prompt": BGE_QUERY_INSTRUCTION, "passage_prompt": None,
                  "collection": COLLECTION_NAME + "__bge-base"},
    "bge-large": {"model": "BAAI/bge-large-en-v1.5", "hf_id": "BAAI/bge-large-en-v1.5",
                  "query_prompt": BGE_QUERY_INSTRUCTION, "passage_prompt": None,
                  "collection": COLLECTION_NAME + "__bge-large"},
    "e5-large":  {"model": "intfloat/e5-large-v2", "hf_id": "intfloat/e5-large-v2",
                  "query_prompt": "query: ", "passage_prompt": "passage: ",
                  "collection": COLLECTION_NAME + "__e5-large"},
}
DEFAULT_EMBED = os.environ.get("EMBED_MODEL", "minilm")
# Chroma HNSW distance for every collection. The baseline collection was created
# with Chroma's default, which is l2; all models emit unit-norm vectors, so l2
# ranks identically to cosine.
CHROMA_SPACE = "l2"

# Retrieval
SEMANTIC_K = 20          # candidates from vector search
BM25_K = 20              # candidates from BM25
RRF_K = 60               # Reciprocal Rank Fusion constant
RERANK_CANDIDATES = 20   # fused candidates passed to the cross-encoder
MIN_RERANK_SCORE = -2.0  # cross-encoder score cutoff
MAX_RESULTS = 10         # passages sent to the LLM at most
