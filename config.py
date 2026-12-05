"""Central configuration. Every tunable value used by the pipeline lives here,
so an experiment (e.g. a different embedding model) is a one-line change."""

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

# Retrieval
SEMANTIC_K = 20          # candidates from vector search
BM25_K = 20              # candidates from BM25
RRF_K = 60               # Reciprocal Rank Fusion constant
RERANK_CANDIDATES = 20   # fused candidates passed to the cross-encoder
MIN_RERANK_SCORE = -2.0  # cross-encoder score cutoff
MAX_RESULTS = 10         # passages sent to the LLM at most
