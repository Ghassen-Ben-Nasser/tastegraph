"""Run the API with uvicorn: ``uv run tastegraph-api``."""

import os

import uvicorn


def main() -> None:
    """Start uvicorn on ``TASTEGRAPH_API_HOST``:``TASTEGRAPH_API_PORT`` (default 127.0.0.1:8000)."""
    uvicorn.run(
        "tastegraph_api.main:app",
        host=os.environ.get("TASTEGRAPH_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("TASTEGRAPH_API_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
