"""Run the API with uvicorn: ``uv run tastegraph-api`` (settings from ``TASTEGRAPH_*``)."""

import uvicorn

from tastegraph_api.settings import Settings


def main() -> None:
    """Start uvicorn on ``TASTEGRAPH_API_HOST``:``TASTEGRAPH_API_PORT`` (default 127.0.0.1:8000)."""
    settings = Settings()
    uvicorn.run(
        "tastegraph_api.main:app_factory",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.workers,
        # X-Forwarded-For is interpreted by the rate limiter only (trusted_proxy_hops); uvicorn
        # must not rewrite the peer address from a client-controlled header.
        proxy_headers=False,
        limit_concurrency=settings.limit_concurrency,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
