# CPU image of the API. The models and the MiniLM index are built in, so the
# container starts and serves retrieval without network access.
#
#   docker build -t paper-rag .
#   docker run --rm -p 8000:8000 paper-rag
#
# No secrets in the image. MAX_SPEND_USD is not set here, so it is 0: /query
# refuses anything that would cost money until you set it at run time.
FROM python:3.12.7-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

WORKDIR /app

# Same versions as requirements.lock. torch first, from the CPU wheel index
# (the default index would pull the CUDA build and several GB of NVIDIA libraries).
COPY requirements.txt requirements.lock ./
RUN pip install --no-deps torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt -c requirements.lock

# Models and the tokenizer used for cost estimates, in a layer that only
# changes when the model names, revisions or dependencies do.
COPY config.py ./
RUN python -c "import config; \
from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer(config.EMBEDDING_MODEL, revision=config.EMBEDDING_MODELS['minilm']['revision']); \
CrossEncoder(config.CROSS_ENCODER_MODEL, revision=config.CROSS_ENCODER_REVISION); \
import tiktoken; tiktoken.get_encoding('o200k_base')"

# The index, built from the committed PDFs with the pinned PyMuPDF.
COPY ingest.py ./
COPY src ./src
COPY data/documents ./data/documents
RUN python ingest.py

COPY app ./app

# Everything is baked in: never call out to the Hugging Face Hub at run time.
ENV HF_HUB_OFFLINE=1

# Non-root. Only the index (Chroma opens SQLite read-write) and the LLM cache
# and spend ledger are writable.
RUN useradd --system --uid 10001 --no-create-home app \
 && mkdir -p /app/.llm_cache \
 && chown -R app /app/.chroma /app/.llm_cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
