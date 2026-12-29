from fastapi.testclient import TestClient

from tastegraph_api import __version__
from tastegraph_api.main import create_app


def test_health_ok() -> None:
    client = TestClient(create_app())
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_openapi_lists_health() -> None:
    client = TestClient(create_app())
    schema = client.get("/openapi.json").json()
    assert "/v1/health" in schema["paths"]
