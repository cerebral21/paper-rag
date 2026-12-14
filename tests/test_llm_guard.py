"""Spending guard: estimate, cache, ledger, cap. No network: the client is a fake."""
import json
import threading
from types import SimpleNamespace

import pytest

import config
from src import llm as llm_mod
from src.llm import GuardedLLM, MissingAPIKey, SpendCapExceeded, cost_usd, estimate_usd


class FakeClient:
    def __init__(self, text="answer", in_tok=1000, out_tok=100):
        self.calls = 0
        self.text, self.in_tok, self.out_tok = text, in_tok, out_tok

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content=f"{self.text} {self.calls}",
                               usage_metadata={"input_tokens": self.in_tok,
                                               "output_tokens": self.out_tok})


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def make(tmp_path, cap=1.0, scope="ledger", client=None):
    client = client or FakeClient()
    return GuardedLLM(cap, scope=scope, cache_dir=str(tmp_path),
                      client_factory=lambda: client), client


def test_cost_uses_configured_prices():
    assert cost_usd(1_000_000, 0) == pytest.approx(config.LLM_PRICE_INPUT_PER_1M)
    assert cost_usd(0, 1_000_000) == pytest.approx(config.LLM_PRICE_OUTPUT_PER_1M)
    assert config.LLM_PRICE_INPUT_PER_1M == 0.15 and config.LLM_PRICE_OUTPUT_PER_1M == 0.60


def test_estimate_is_upper_bound_with_max_output():
    p = "hello world"
    n = llm_mod.prompt_tokens(p)
    assert n >= 2 + llm_mod.MESSAGE_OVERHEAD_TOKENS - 1
    assert estimate_usd(p) == pytest.approx(cost_usd(n, config.LLM_MAX_TOKENS))


def test_second_call_is_cached_and_free(tmp_path, key):
    g, client = make(tmp_path)
    a = g.complete("prompt A")
    b = g.complete("prompt A")
    assert client.calls == 1
    assert not a.cached and b.cached
    assert b.text == a.text and b.cost_usd == 0.0
    assert a.cost_usd == pytest.approx(cost_usd(1000, 100))


def test_cache_survives_a_new_instance(tmp_path, key):
    g1, c1 = make(tmp_path)
    g1.complete("prompt A")
    g2, c2 = make(tmp_path, cap=0.0)       # zero cap: only a cache hit can succeed
    assert g2.complete("prompt A").cached
    assert c2.calls == 0


def test_ledger_records_actual_cost(tmp_path, key):
    g, _ = make(tmp_path)
    g.complete("p1")
    g.complete("p2")
    g.complete("p1")                        # cached: not recorded
    lines = [json.loads(x) for x in open(g.ledger_path, encoding="utf-8")]
    assert len(lines) == 2
    assert g.ledger_total() == pytest.approx(2 * cost_usd(1000, 100))


def test_cap_refuses_before_sending(tmp_path, key):
    g, client = make(tmp_path, cap=estimate_usd("p") / 2)
    with pytest.raises(SpendCapExceeded):
        g.complete("p")
    assert client.calls == 0
    assert g.ledger_total() == 0.0


def test_ledger_scope_counts_earlier_spend(tmp_path, key):
    g1, _ = make(tmp_path)
    g1.complete("p1")
    spent = g1.ledger_total()
    # New instance, cap just above what was already spent: next call must be refused.
    g2, c2 = make(tmp_path, cap=spent + estimate_usd("p2") / 2)
    with pytest.raises(SpendCapExceeded):
        g2.complete("p2")
    assert c2.calls == 0


def test_session_scope_ignores_earlier_spend(tmp_path, key):
    g1, _ = make(tmp_path)
    g1.complete("p1")
    g2, c2 = make(tmp_path, cap=estimate_usd("p2") * 1.01, scope="session")
    g2.complete("p2")
    assert c2.calls == 1
    assert g2.spent() == pytest.approx(cost_usd(1000, 100))


def test_missing_key_refuses_before_sending(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    g, client = make(tmp_path)
    with pytest.raises(MissingAPIKey):
        g.complete("p")
    assert client.calls == 0


def test_concurrent_calls_cannot_overspend(tmp_path, key):
    # Cap allows exactly one call; ten threads race for it.
    client = FakeClient(in_tok=10_000, out_tok=config.LLM_MAX_TOKENS)
    cap = estimate_usd("q0") * 1.5
    g, _ = make(tmp_path, cap=cap, client=client)
    errors = []

    def run(i):
        try:
            g.complete(f"q{i}")
        except SpendCapExceeded as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # The first call is allowed (spent 0 + estimate <= cap); its recorded cost
    # takes spend past the cap, so every other call must be refused.
    assert client.calls == 1
    assert len(errors) == 9
