"""FastAPI service over the RAG pipeline.

    uvicorn app.main:app --port 8000

GET  /health    status, embedding model, chunk count, spend cap
POST /retrieve  retrieval only (no OpenAI call, no cost)
POST /query     retrieval + grounded answer (OpenAI, cached, behind MAX_SPEND_USD)

Models load once at startup. EMBED_MODEL selects the embedding model (default
minilm; e5-large needs its collection, see scripts/ingest_model.py). The OpenAI
key is read from OPENAI_API_KEY in the environment only (.env is not read).
"""
import src.quiet  # noqa: F401  (must come before HF/LangChain imports)

import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import config
from app.logs import log_request
from src.generation import generate
from src.llm import GuardedLLM, MissingAPIKey, SpendCapExceeded
from src.retrieval import RETRIEVAL_CONFIGS

MAX_QUESTION_CHARS = 1000


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    config: Literal[RETRIEVAL_CONFIGS] = "full"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class Passage(BaseModel):
    rank: int
    chunk_id: str | None
    source: str
    page: int | None
    score: float
    text: str


class RetrieveResponse(BaseModel):
    config: str
    embed: str
    passages: list[Passage]
    latency_ms: dict[str, float]


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    llm_called: bool
    cached: bool
    cost_usd: float
    embed: str
    passages: list[Passage]
    latency_ms: dict[str, float]


def _load_pipeline():
    from src.pipeline import Pipeline
    return Pipeline(embed=config.DEFAULT_EMBED)


def create_app(pipeline=None, llm=None):
    """pipeline / llm are injected by tests; by default both are built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline if pipeline is not None else _load_pipeline()
        app.state.llm = llm if llm is not None else GuardedLLM(config.MAX_SPEND_USD,
                                                               scope="ledger")
        yield

    app = FastAPI(title="paper-rag", lifespan=lifespan)
    retrieval_lock = threading.Lock()   # models are shared; serve one retrieval at a time

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        request.state.log = {}
        request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            log_request(request_id, request.method, request.url.path, status,
                        (time.perf_counter() - t0) * 1000.0, request.state.log)

    @app.get("/health")
    def health(request: Request):
        p, g = request.app.state.pipeline, request.app.state.llm
        return {"status": "ok", "embed": p.embed, "embedding_model": p.embedding_model,
                "chunks": p.n_chunks, "llm_model": config.LLM_MODEL,
                "spend": {"cap_usd": g.cap_usd, "spent_usd": round(g.spent(), 6),
                          "remaining_usd": round(g.remaining(), 6)}}

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(body: RetrieveRequest, request: Request):
        p = request.app.state.pipeline
        with retrieval_lock:
            r = p.retrieve(body.question, body.config)
        request.state.log.update(config=body.config, embed=p.embed,
                                 question_chars=len(body.question),
                                 n_passages=len(r["passages"]), latency_ms=r["latency_ms"])
        return {"config": body.config, "embed": p.embed, "passages": r["passages"],
                "latency_ms": r["latency_ms"]}

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest, request: Request):
        p, g = request.app.state.pipeline, request.app.state.llm
        log = request.state.log
        log.update(config="full", embed=p.embed, question_chars=len(body.question))
        try:
            with retrieval_lock:
                r = p.retrieve(body.question, "full")
            log.update(n_passages=len(r["passages"]), latency_ms=r["latency_ms"])
            t0 = time.perf_counter()
            gen = generate(body.question, r["_docs"], g, source="api")
        except SpendCapExceeded as e:
            log["refused"] = "spend_cap"
            raise HTTPException(status_code=402, detail=f"spend cap reached: {e}")
        except MissingAPIKey:
            log["refused"] = "no_api_key"
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
        lat = r["latency_ms"]
        lat["generation"] = (time.perf_counter() - t0) * 1000.0
        lat["total"] += lat["generation"]
        log.update(abstained=gen.abstained,
                   llm_called=gen.llm_called, cached=gen.cached, cost_usd=gen.cost_usd)
        return {"answer": gen.answer, "abstained": gen.abstained, "llm_called": gen.llm_called,
                "cached": gen.cached, "cost_usd": gen.cost_usd, "embed": p.embed,
                "passages": r["passages"], "latency_ms": lat}

    return app


app = create_app()
