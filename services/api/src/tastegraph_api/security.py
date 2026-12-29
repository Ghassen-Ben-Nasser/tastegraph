"""Anonymous session tokens: generation, hashing and request hashing (ADR-0005 decision 8)."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any

__all__ = ["TOKEN_PREFIX", "hash_token", "new_resume_token", "request_hash", "tokens_match"]

TOKEN_PREFIX = "tg_rt_"  # noqa: S105 - a public prefix, not a secret


def new_resume_token() -> str:
    """A fresh resume token: prefix + 32 random bytes, URL-safe base64 (49 characters)."""
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_token(token: str) -> bytes:
    """SHA-256 of the token; only this digest is stored (``sessions.resume_token_hash``)."""
    return hashlib.sha256(token.encode()).digest()


def tokens_match(token: str, stored_hash: bytes) -> bool:
    """Constant-time comparison of a presented token against the stored hash."""
    return hmac.compare_digest(hash_token(token), bytes(stored_hash))


def request_hash(payload: Any) -> bytes:
    """SHA-256 over canonical JSON (sorted keys, no whitespace) of a request payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).digest()
