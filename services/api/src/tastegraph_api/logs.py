"""Structured JSON logging with per-request context (request id, session id, strategy).

The context lives in :mod:`contextvars`, so it follows the request through ``await`` points
without being passed around. Every record is one JSON object per line on stderr.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "JsonFormatter",
    "bind",
    "configure_logging",
    "current_request_id",
    "request_id_var",
    "session_id_var",
    "strategy_var",
]

request_id_var: ContextVar[str | None] = ContextVar("tastegraph_request_id", default=None)
session_id_var: ContextVar[str | None] = ContextVar("tastegraph_session_id", default=None)
strategy_var: ContextVar[str | None] = ContextVar("tastegraph_strategy", default=None)

_RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "color_message",  # uvicorn: ANSI duplicate of msg
}


def current_request_id() -> str | None:
    """The request id bound to the current context, if any."""
    return request_id_var.get()


def bind(*, session_id: str | None = None, strategy: str | None = None) -> None:
    """Attach session / strategy to the log context of the current request."""
    if session_id is not None:
        session_id_var.set(session_id)
    if strategy is not None:
        strategy_var.set(strategy)


class JsonFormatter(logging.Formatter):
    """Render a record as a single-line JSON object (extra ``logger.info(..., extra=)`` kept)."""

    def format(self, record: logging.LogRecord) -> str:
        """Format ``record`` as JSON with timestamp, level, logger, message and context."""
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, var in (
            ("request_id", request_id_var),
            ("session_id", session_id_var),
            ("strategy", strategy_var),
        ):
            value = var.get()
            if value is not None:
                out[key] = value
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                out[key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str, separators=(",", ":"))


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    """Install one stderr handler on the root logger (idempotent) and route uvicorn through it."""
    handler = logging.StreamHandler(sys.stderr)
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    # The API writes its own structured access log (tastegraph.access).
    logging.getLogger("uvicorn.access").disabled = True
    logging.getLogger("httpx").setLevel(logging.WARNING)
