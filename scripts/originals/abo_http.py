"""Minimal keep-alive HTTPS client for byte-range reads from the public ABO S3 bucket.

Standard library only (``http.client``), so the scripts run under ``python3 -I`` without the
workspace virtualenv. One ``RangeClient`` holds one persistent connection; it is not
thread-safe, so concurrent fetchers create one client per worker thread.
"""

from __future__ import annotations

import dataclasses
import http.client
import time
import urllib.parse

ABO_BUCKET = "https://amazon-berkeley-objects.s3.amazonaws.com"
ORIGINAL_TAR_URL = f"{ABO_BUCKET}/archives/abo-images-original.tar"
ORIGINAL_PREFIX_URL = f"{ABO_BUCKET}/images/original"
USER_AGENT = "tastegraph-originals-probe/0.1"


class HttpError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


@dataclasses.dataclass(frozen=True)
class HeadInfo:
    status: int
    content_length: int
    etag: str
    accept_ranges: str
    content_type: str


@dataclasses.dataclass
class Stats:
    requests: int = 0
    bytes_downloaded: int = 0
    retries: int = 0


def split_url(url: str) -> tuple[str, str]:
    """Return ``(host, path_with_query)``; only https URLs are accepted."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"only https URLs are supported: {url!r}")
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    host = parts.hostname if parts.port is None else f"{parts.hostname}:{parts.port}"
    return host, path


class RangeClient:
    """Persistent HTTPS connection with retry/backoff for GET-range and HEAD requests."""

    def __init__(
        self, host: str, timeout: float = 30.0, max_retries: int = 5, keepalive: bool = True
    ) -> None:
        self.host = host
        self.keepalive = keepalive
        self.timeout = timeout
        self.max_retries = max_retries
        self.stats = Stats()
        self._conn: http.client.HTTPSConnection | None = None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _connection(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        return self._conn

    def _request(
        self, method: str, path: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        connection = "keep-alive" if self.keepalive else "close"
        hdrs = {"User-Agent": USER_AGENT, "Connection": connection, **headers}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                conn = self._connection()
                conn.request(method, path, headers=hdrs)
                resp = conn.getresponse()
                body = resp.read()
                self.stats.requests += 1
                self.stats.bytes_downloaded += len(body)
                status = resp.status
                rh = {k.lower(): v for k, v in resp.getheaders()}
                if resp.will_close or not self.keepalive:
                    self.close()
                if status in (429, 500, 502, 503, 504):
                    raise HttpError(status, "retryable")
                return status, rh, body
            except (OSError, http.client.HTTPException, HttpError) as exc:
                last = exc
                self.close()
                if attempt == self.max_retries:
                    break
                self.stats.retries += 1
                time.sleep(min(30.0, 0.5 * 2**attempt))
        raise RuntimeError(f"{method} {path} failed after retries: {last}")

    def head(self, path: str) -> HeadInfo:
        status, h, _ = self._request("HEAD", path, {})
        return HeadInfo(
            status=status,
            content_length=int(h.get("content-length", "0")),
            etag=h.get("etag", ""),
            accept_ranges=h.get("accept-ranges", ""),
            content_type=h.get("content-type", ""),
        )

    def get_range(self, path: str, start: int, length: int) -> bytes:
        """Bytes ``[start, start+length)``; shorter only at EOF (416 -> ``b""``)."""
        if length <= 0:
            return b""
        end = start + length - 1
        status, h, body = self._request("GET", path, {"Range": f"bytes={start}-{end}"})
        if status == 416:
            return b""
        if status != 206:
            raise HttpError(status, f"expected 206 Partial Content for {path}")
        cr = h.get("content-range", "")
        if not cr.startswith(f"bytes {start}-"):
            raise HttpError(status, f"unexpected Content-Range {cr!r}")
        return body

    def get(self, path: str) -> bytes:
        status, _, body = self._request("GET", path, {})
        if status != 200:
            raise HttpError(status, f"GET {path}")
        return body
