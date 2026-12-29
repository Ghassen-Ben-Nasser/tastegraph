"""FastAPI application factory (Day 1 skeleton: health endpoint only)."""

from typing import Literal

from fastapi import APIRouter, FastAPI
from pydantic import BaseModel

from tastegraph_api import __version__


class HealthResponse(BaseModel):
    """Liveness payload. Readiness (DB, object store) is added in Phase 1."""

    status: Literal["ok"]
    version: str


v1 = APIRouter(prefix="/v1")


@v1.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness probe: the process is up and serving requests."""
    return HealthResponse(status="ok", version=__version__)


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(title="Tastegraph API", version=__version__)
    app.include_router(v1)
    return app


app = create_app()
