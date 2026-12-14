"""API endpoints with a fake pipeline (no models) and a mocked LLM (no network)."""
import json
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.main import create_app
from src.llm import GuardedLLM
from src.pipeline import passage_dict


def doc(text, cid, page):
    return Document(page_content=text, metadata={"source": "data\\documents\\a.pdf",
                                                 "page": page, "chunk_id": cid})


class FakePipeline:
    embed, embedding_model, n_chunks = "minilm", "all-MiniLM-L6-v2", 3

    def __init__(self):
        self.docs = [(doc("X is defined as Y.", "aaaa", 2), 3.5),
                     (doc("X is also used for Z.", "bbbb", 5), -1.0)]
        self.calls = []

    def retrieve(self, question, config_name="full"):
        self.calls.append((question, config_name))
        final = [] if "nothing" in question else self.docs
        return {"passages": [passage_dict(i, d, s) for i, (d, s) in enumerate(final, 1)],
                "latency_ms": {"dense": 1.0, "bm25": 0.5, "rrf": 0.1, "reranked": 9.0,
                               "cutoff": 0.01, "total": 10.6},
                "_docs": final}


class FakeClient:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content="X is Y [Passage 1].",
                               usage_metadata={"input_tokens": 400, "output_tokens": 10})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pipeline, client = FakePipeline(), FakeClient()
    llm = GuardedLLM(1.0, cache_dir=str(tmp_path), client_factory=lambda: client)
    with TestClient(create_app(pipeline=pipeline, llm=llm)) as c:
        yield c, pipeline, client, llm


def test_health(setup):
    c, *_ = setup
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["embed"] == "minilm" and body["chunks"] == 3
    assert body["spend"] == {"cap_usd": 1.0, "spent_usd": 0.0, "remaining_usd": 1.0}


def test_retrieve_returns_passages_ids_scores_latency_and_no_llm(setup):
    c, pipeline, client, _ = setup
    r = c.post("/retrieve", json={"question": "What is X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["config"] == "full"
    assert [p["chunk_id"] for p in body["passages"]] == ["aaaa", "bbbb"]
    assert [p["rank"] for p in body["passages"]] == [1, 2]
    assert body["passages"][0] == {"rank": 1, "chunk_id": "aaaa", "source": "a.pdf",
                                   "page": 2, "score": 3.5, "text": "X is defined as Y."}
    assert set(body["latency_ms"]) >= {"dense", "bm25", "rrf", "reranked", "total"}
    assert client.calls == 0
    assert r.headers["X-Request-ID"]


@pytest.mark.parametrize("cfg", ["dense", "bm25", "hybrid_rrf", "full"])
def test_retrieve_passes_config(setup, cfg):
    c, pipeline, *_ = setup
    assert c.post("/retrieve", json={"question": "q", "config": cfg}).status_code == 200
    assert pipeline.calls[-1] == ("q", cfg)


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x" * 1001}, {},
                                     {"question": "q", "config": "nope"}])
def test_retrieve_rejects_bad_input(setup, payload):
    c, *_ = setup
    assert c.post("/retrieve", json=payload).status_code == 422


def test_query_answers_then_serves_from_cache(setup):
    c, _, client, llm = setup
    r1 = c.post("/query", json={"question": "What is X?"}).json()
    r2 = c.post("/query", json={"question": "What is X?"}).json()
    assert r1["answer"] == "X is Y [Passage 1]." == r2["answer"]
    assert r1["llm_called"] and not r1["cached"] and r1["cost_usd"] > 0
    assert r2["cached"] and not r2["llm_called"] and r2["cost_usd"] == 0.0
    assert not r1["abstained"]
    assert client.calls == 1
    assert [p["chunk_id"] for p in r1["passages"]] == ["aaaa", "bbbb"]
    assert "generation" in r1["latency_ms"]
    assert llm.ledger_total() == pytest.approx(r1["cost_usd"])


def test_query_abstains_without_llm_when_no_passages(setup):
    c, _, client, _ = setup
    r = c.post("/query", json={"question": "nothing matches"}).json()
    assert r["abstained"] and not r["llm_called"] and r["passages"] == []
    assert r["answer"].startswith("I don't have enough information")
    assert client.calls == 0


def test_query_refuses_with_402_when_cap_reached(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = FakeClient()
    llm = GuardedLLM(0.0, cache_dir=str(tmp_path), client_factory=lambda: client)
    with TestClient(create_app(pipeline=FakePipeline(), llm=llm)) as c:
        r = c.post("/query", json={"question": "What is X?"})
        assert r.status_code == 402
        assert "spend cap" in r.json()["detail"]
        # Abstentions cost nothing, so they are still served at a zero cap.
        assert c.post("/query", json={"question": "nothing here"}).status_code == 200
    assert client.calls == 0


def test_query_503_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = GuardedLLM(1.0, cache_dir=str(tmp_path), client_factory=FakeClient)
    with TestClient(create_app(pipeline=FakePipeline(), llm=llm)) as c:
        r = c.post("/query", json={"question": "What is X?"})
    assert r.status_code == 503


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def logged(c, *requests):
    h = ListHandler()
    logger = logging.getLogger("paper_rag.access")
    logger.addHandler(h)
    try:
        for path, payload in requests:
            c.post(path, json=payload)
    finally:
        logger.removeHandler(h)
    return h.lines


def test_one_json_log_line_per_request_without_question_text(setup):
    c, *_ = setup
    lines = logged(c, ("/retrieve", {"question": "secret question text"}),
                   ("/query", {"question": "What is X?"}))
    assert len(lines) == 2
    recs = [json.loads(x) for x in lines]
    assert [r["path"] for r in recs] == ["/retrieve", "/query"]
    assert all(r["status"] == 200 and "duration_ms" in r and "request_id" in r for r in recs)
    assert recs[0]["latency_ms"]["reranked"] == 9.0
    assert recs[0]["question_chars"] == len("secret question text")
    assert recs[1]["llm_called"] is True
    assert recs[1]["cost_usd"] == pytest.approx(400 * 0.15e-6 + 10 * 0.60e-6)
    assert "secret question text" not in "".join(lines)


def test_error_requests_are_logged_with_status(setup):
    c, *_ = setup
    lines = logged(c, ("/retrieve", {"question": ""}))
    assert [json.loads(x)["status"] for x in lines] == [422]


def test_access_logger_is_not_silenced_by_quiet():
    assert logging.getLogger("paper_rag.access").isEnabledFor(logging.INFO)


def test_refused_query_is_logged_with_retrieval_latency(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = GuardedLLM(0.0, cache_dir=str(tmp_path), client_factory=FakeClient)
    with TestClient(create_app(pipeline=FakePipeline(), llm=llm)) as c:
        lines = logged(c, ("/query", {"question": "What is X?"}))
    rec = json.loads(lines[0])
    assert rec["status"] == 402 and rec["refused"] == "spend_cap"
    assert rec["n_passages"] == 2 and rec["latency_ms"]["reranked"] == 9.0
