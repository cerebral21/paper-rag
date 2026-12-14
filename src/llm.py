"""Guarded OpenAI calls: cost estimate, disk cache, spend ledger and a hard cap.

Every paid call in this repo goes through GuardedLLM (CLAUDE.md hard rule 2):

- The estimate is an upper bound: exact prompt tokens (tiktoken o200k_base plus
  a per-message allowance) plus the full LLM_MAX_TOKENS of output.
- Responses are cached on disk, keyed by model, temperature, max_tokens and the
  exact prompt, so a rerun costs nothing. A cache hit never counts toward a cap.
- The actual cost of every real call (from the response's token usage) is
  appended to a ledger, LLM_CACHE_DIR/spend.jsonl.
- A call is refused, before any request is sent, if spent + estimate > cap.

The cap's scope is either "ledger" (all spend ever recorded in the ledger: the
API uses this, so a restart does not reset it) or "session" (spend by this
GuardedLLM object only: batch scripts use this with their --cap).
"""
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass

import config

# Chat-format overhead per request (role markers, priming). Generous on purpose:
# the estimate must not undercount.
MESSAGE_OVERHEAD_TOKENS = 16

_encoder = None


def _enc():
    global _encoder
    if _encoder is None:
        import tiktoken
        _encoder = tiktoken.get_encoding("o200k_base")  # GPT-4o / 4o-mini
    return _encoder


def prompt_tokens(prompt):
    return len(_enc().encode(prompt)) + MESSAGE_OVERHEAD_TOKENS


def cost_usd(input_tokens, output_tokens):
    return (input_tokens * config.LLM_PRICE_INPUT_PER_1M
            + output_tokens * config.LLM_PRICE_OUTPUT_PER_1M) / 1e6


def estimate_usd(prompt):
    """Upper-bound cost of one uncached call: exact input + max output."""
    return cost_usd(prompt_tokens(prompt), config.LLM_MAX_TOKENS)


def cache_key(prompt):
    payload = json.dumps({"model": config.LLM_MODEL,
                          "temperature": config.LLM_TEMPERATURE,
                          "max_tokens": config.LLM_MAX_TOKENS,
                          "prompt": prompt}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SpendCapExceeded(RuntimeError):
    """The call would take spend past the cap. Nothing was sent."""


class MissingAPIKey(RuntimeError):
    """OPENAI_API_KEY is not set in the environment. Nothing was sent."""


@dataclass
class LLMResult:
    text: str
    cached: bool
    cost_usd: float          # actual cost of this call; 0.0 for a cache hit
    input_tokens: int | None
    output_tokens: int | None


def _default_client():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE,
                      max_tokens=config.LLM_MAX_TOKENS)


class GuardedLLM:
    def __init__(self, cap_usd, scope="ledger", cache_dir=None, client_factory=None):
        if scope not in ("ledger", "session"):
            raise ValueError("scope must be 'ledger' or 'session'")
        self.cap_usd = float(cap_usd)
        self.scope = scope
        self.cache_dir = cache_dir or config.LLM_CACHE_DIR
        self.ledger_path = os.path.join(self.cache_dir, "spend.jsonl")
        self._client_factory = client_factory or _default_client
        self._client = None
        self._session_spent = 0.0
        self._lock = threading.Lock()

    # ---- cache ---------------------------------------------------------
    def _cache_path(self, key):
        return os.path.join(self.cache_dir, "responses", key[:2], key + ".json")

    def cached(self, prompt):
        path = self._cache_path(cache_key(prompt))
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _write_json(self, path, obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)

    # ---- spend ---------------------------------------------------------
    def ledger_total(self):
        if not os.path.exists(self.ledger_path):
            return 0.0
        total = 0.0
        with open(self.ledger_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total += float(json.loads(line)["cost_usd"])
        return total

    def spent(self):
        return self.ledger_total() if self.scope == "ledger" else self._session_spent

    def remaining(self):
        return max(0.0, self.cap_usd - self.spent())

    # ---- call ----------------------------------------------------------
    def complete(self, prompt, source="unknown"):
        key = cache_key(prompt)
        hit = self.cached(prompt)
        if hit is not None:
            return LLMResult(hit["text"], True, 0.0,
                             hit.get("input_tokens"), hit.get("output_tokens"))
        # One paid call at a time, so concurrent requests cannot both pass the cap.
        with self._lock:
            hit = self.cached(prompt)
            if hit is not None:
                return LLMResult(hit["text"], True, 0.0,
                                 hit.get("input_tokens"), hit.get("output_tokens"))
            est = estimate_usd(prompt)
            spent = self.spent()
            if spent + est > self.cap_usd:
                raise SpendCapExceeded(
                    f"estimated ${est:.6f} would exceed the cap: spent ${spent:.6f} "
                    f"of ${self.cap_usd:.6f} ({self.scope} scope)")
            if not os.environ.get("OPENAI_API_KEY"):
                raise MissingAPIKey("OPENAI_API_KEY is not set")
            if self._client is None:
                self._client = self._client_factory()
            response = self._client.invoke(prompt)
            usage = getattr(response, "usage_metadata", None) or {}
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            actual = cost_usd(in_tok, out_tok) if in_tok is not None and out_tok is not None else est
            record = {"text": response.content, "model": config.LLM_MODEL,
                      "input_tokens": in_tok, "output_tokens": out_tok,
                      "cost_usd": actual, "created": time.time()}
            self._write_json(self._cache_path(key), record)
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "key": key, "source": source,
                                    "input_tokens": in_tok, "output_tokens": out_tok,
                                    "cost_usd": actual}) + "\n")
            self._session_spent += actual
            return LLMResult(response.content, False, actual, in_tok, out_tok)
