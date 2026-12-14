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
# Hugging Face commit hashes. Every load passes one, so a new upstream commit
# cannot change results. Embedding revisions (below) are the ones recorded in
# eval/runs/ingest_*.json; the cross-encoder's is its main as of 2026-12-14.
CROSS_ENCODER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
COLLECTION_NAME = "tech_docs"

# Embedding models compared in Phase 2. All collections are built from the same
# chunk store. "minilm" is the baseline and is loaded exactly as before (no
# prompts, no extra encode kwargs). Select with --embed or the EMBED_MODEL env var.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODELS = {
    "minilm":    {"model": EMBEDDING_MODEL, "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
                  "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                  "query_prompt": None, "passage_prompt": None,
                  "collection": COLLECTION_NAME},
    "bge-base":  {"model": "BAAI/bge-base-en-v1.5", "hf_id": "BAAI/bge-base-en-v1.5",
                  "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
                  "query_prompt": BGE_QUERY_INSTRUCTION, "passage_prompt": None,
                  "collection": COLLECTION_NAME + "__bge-base"},
    "bge-large": {"model": "BAAI/bge-large-en-v1.5", "hf_id": "BAAI/bge-large-en-v1.5",
                  "revision": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
                  "query_prompt": BGE_QUERY_INSTRUCTION, "passage_prompt": None,
                  "collection": COLLECTION_NAME + "__bge-large"},
    "e5-large":  {"model": "intfloat/e5-large-v2", "hf_id": "intfloat/e5-large-v2",
                  "revision": "f169b11e22de13617baa190a028a32f3493550b6",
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

# Generation spending (CLAUDE.md hard rule 2). GPT-4o-mini standard-tier prices,
# checked 2026-12-14 at https://developers.openai.com/api/docs/pricing
# ("| gpt-4o-mini | $0.15 | $0.60 | $0.075 |"). Re-check before relying on them.
LLM_PRICE_INPUT_PER_1M = 0.15
LLM_PRICE_OUTPUT_PER_1M = 0.60
# Output cap. The longest answer in results_25_final/ is 270 tokens (o200k_base),
# so this cap truncates none of them; it makes the cost estimate a strict upper bound.
LLM_MAX_TOKENS = 1024
LLM_CACHE_DIR = os.environ.get("LLM_CACHE_DIR", "./.llm_cache")
# Lifetime cap for the API's /query endpoint (all spend recorded in the ledger
# under LLM_CACHE_DIR). Unset means 0: /query serves only cached answers and
# abstentions, and refuses anything that would cost money.
MAX_SPEND_USD = float(os.environ.get("MAX_SPEND_USD", "0"))
