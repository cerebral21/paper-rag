"""Structured access log: one JSON line per request on stdout.

The question text is not logged (only its length is, via the endpoint's fields),
so logs from a public deployment hold no user input.
"""
import json
import logging
import sys
import time

_logger = logging.getLogger("paper_rag.access")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_handler)
_logger.setLevel(logging.INFO)
_logger.propagate = False   # src.quiet raises the root logger to ERROR


def _round(v, key=""):
    """Milliseconds to 3 decimals; USD amounts keep 8 (a call costs ~$0.0001)."""
    if isinstance(v, float):
        return round(v, 8) if "usd" in key else round(v, 3)
    if isinstance(v, dict):
        return {k: _round(x, k) for k, x in v.items()}
    return v


def log_request(request_id, method, path, status, duration_ms, fields):
    record = {"ts": round(time.time(), 3), "request_id": request_id, "method": method,
              "path": path, "status": status, "duration_ms": duration_ms}
    record.update(fields or {})
    _logger.info(json.dumps(_round(record), ensure_ascii=False))
