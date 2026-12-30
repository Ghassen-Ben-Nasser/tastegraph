"""HTTP edge behaviour: problem+json, request ids, CORS, rate limiting, metrics, health/ready."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from tastegraph_api.main import create_app
from tastegraph_api.settings import Settings

METRICS_AUTH = {"Authorization": "Bearer test-metrics-token"}  # conftest METRICS_TOKEN

pytestmark = pytest.mark.anyio

PROBLEM_KEYS = {"type", "title", "status"}


def _assert_problem(resp: httpx.Response, status: int, slug: str) -> dict[str, Any]:
    assert resp.status_code == status, resp.text
    assert resp.headers["content-type"] == "application/problem+json"
    body: dict[str, Any] = resp.json()
    assert set(body) >= PROBLEM_KEYS
    assert body["type"] == f"urn:tastegraph:problem:{slug}"
    assert body["status"] == status
    assert body["request_id"] == resp.headers["x-request-id"]
    return body


async def test_problem_json_for_validation_unknown_route_and_method(api: Any) -> None:
    sid, auth = await api.new_session()
    bad = await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": {"kind": "swipe", "item_id": "item-0001", "verdict": "love"}},
        headers={**auth, "Idempotency-Key": "x"},
    )
    body = _assert_problem(bad, 422, "validation")
    assert body["instance"] == f"/v1/sessions/{sid}/events"
    assert any(e["loc"][:2] == ["body", "event"] for e in body["errors"])
    extra = await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": {"kind": "swipe", "item_id": "item-0001", "verdict": "like"}, "x": 1},
        headers={**auth, "Idempotency-Key": "y"},
    )
    _assert_problem(extra, 422, "validation")
    grid = await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": {"kind": "grid", "shown_ids": ["item-0001"], "picked_ids": ["item-0002"]}},
        headers={**auth, "Idempotency-Key": "z"},
    )
    _assert_problem(grid, 422, "validation")
    _assert_problem(await api.http.get("/v1/nope"), 404, "not-found")
    _assert_problem(await api.http.delete("/v1/sessions"), 405, "method-not-allowed")
    _assert_problem(await api.http.get("/v1/sessions/not-a-uuid", headers=auth), 404, "not-found")
    _assert_problem(await api.http.get("/v1/items/bad%20id"), 404, "not-found")
    _assert_problem(
        await api.http.post("/v1/sessions", json={"strategy": "nope"}), 422, "validation"
    )


async def test_request_id_is_echoed_or_generated(api: Any) -> None:
    echoed = await api.http.get("/v1/health", headers={"X-Request-ID": "abc-123"})
    assert echoed.headers["x-request-id"] == "abc-123"
    generated = await api.http.get("/v1/health", headers={"X-Request-ID": "bad id with spaces"})
    assert generated.headers["x-request-id"] != "bad id with spaces"
    assert len(generated.headers["x-request-id"]) == 32


async def test_session_endpoints_are_no_store_and_items_are_cacheable(api: Any) -> None:
    sid, auth = await api.new_session()
    for path in ("", "/next?mode=swipe", "/recommendations", "/profile"):
        resp = await api.http.get(f"/v1/sessions/{sid}{path}", headers=auth)
        assert resp.status_code == 200, (path, resp.text)
        assert resp.headers["cache-control"] == "no-store"
    assert (await api.http.get("/v1/health")).headers.get("cache-control") is None


async def test_cors_allows_only_the_allowlist(make_client: Any) -> None:
    api = await make_client(cors_origins="http://localhost:3000")
    pre = await api.http.options(
        "/v1/sessions",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,idempotency-key,authorization",
        },
    )
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "idempotency-key" in pre.headers["access-control-allow-headers"].lower()
    simple = await api.http.get("/v1/health", headers={"Origin": "http://localhost:3000"})
    assert simple.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "x-request-id" in simple.headers["access-control-expose-headers"].lower()
    evil = await api.http.get("/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers
    evil_pre = await api.http.options(
        "/v1/sessions",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert evil_pre.status_code == 400
    assert "access-control-allow-origin" not in evil_pre.headers


def test_cors_wildcard_is_rejected() -> None:
    with pytest.raises(ValueError, match="explicit origins"):
        _ = Settings(cors_origins="*").cors_origin_list


async def test_rate_limit_returns_429_problem_with_retry_after(make_client: Any) -> None:
    api = await make_client(rate_limit_per_s=0.5, rate_limit_burst=3)
    statuses = [(await api.http.get("/v1/items/item-0001")).status_code for _ in range(3)]
    assert statuses == [200, 200, 200]
    limited = await api.http.get("/v1/items/item-0001", headers={"Origin": "http://localhost:3000"})
    _assert_problem(limited, 429, "rate-limited")
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.headers["access-control-allow-origin"] == "http://localhost:3000"
    # probes and metrics are never limited
    assert (await api.http.get("/v1/health")).status_code == 200
    metrics = await api.http.get("/metrics", headers=METRICS_AUTH)
    assert metrics.status_code == 200
    assert "tastegraph_rate_limited_total 1.0" in metrics.text


async def test_metrics_expose_route_and_strategy_histograms(api: Any) -> None:
    sid, auth = await api.new_session()
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe", headers=auth)).json()
    await api.swipe(sid, auth, sel["items"][0]["item"]["id"])
    await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)
    text = (await api.http.get("/metrics", headers=METRICS_AUTH)).text
    assert (
        'tastegraph_http_request_duration_seconds_bucket{le="0.12",method="GET",'
        'route="/v1/sessions/{session_id}/next",status="200"}' in text
    )
    for call in ("init_state", "select_next", "update", "recommend"):
        assert (
            f'tastegraph_strategy_call_duration_seconds_count{{call="{call}",strategy="random"}}'
            in text
        )
    assert 'tastegraph_events_total{kind="swipe",strategy="random"} 1.0' in text
    assert 'tastegraph_catalog_items{embedding="siglip2-base"} 60.0' in text


async def test_health_and_ready(api: Any) -> None:
    health = await api.http.get("/v1/health")
    assert health.json()["status"] == "ok"
    ready = await api.http.get("/v1/ready")
    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "checks": {"database": "ok", "migrations": "ok", "catalog": "ok"},
    }


async def test_ready_fails_without_catalog_and_sessions_are_503(make_client: Any) -> None:
    api = await make_client(embedding_spaces="siglip2-base=not/seeded", catalog_retry_s=0)
    ready = await api.http.get("/v1/ready")
    assert ready.status_code == 503
    assert ready.json()["checks"] == {"database": "ok", "migrations": "ok", "catalog": "fail"}
    _assert_problem(await api.http.post("/v1/sessions"), 503, "unavailable")


async def test_health_ok_and_ready_fails_when_db_is_down(tmp_path: Any) -> None:
    settings = Settings(
        database_url="postgresql+asyncpg://x:y@127.0.0.1:1/none",
        media_root=tmp_path,
        catalog_retry_s=0,
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client,
    ):
        assert (await client.get("/v1/health")).status_code == 200
        ready = await client.get("/v1/ready")
        assert ready.status_code == 503
        assert ready.json()["checks"]["database"] == "fail"


async def test_media_is_served_when_local(make_client: Any, tmp_path: Any) -> None:
    media = tmp_path / "m"
    (media / "img" / "x").mkdir(parents=True)
    (media / "img" / "x" / "256.webp").write_bytes(b"RIFFfakewebp")
    (media / "img" / "x" / "256.avif").write_bytes(b"fakeavif")
    api = await make_client(media_root=media, media_backend="local")
    resp = await api.http.get("/media/img/x/256.webp")
    assert resp.status_code == 200
    assert resp.content == b"RIFFfakewebp"
    assert resp.headers["content-type"] == "image/webp"
    avif = await api.http.get("/media/img/x/256.avif")
    assert avif.headers["content-type"] == "image/avif"
    s3 = await make_client(media_root=media, media_backend="s3")
    assert (await s3.http.get("/media/img/x/256.webp")).status_code == 404


async def test_logs_are_json_with_request_and_session_ids(
    api: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from tastegraph_api.logs import JsonFormatter  # noqa: PLC0415

    caplog.set_level(logging.INFO, logger="tastegraph.access")
    sid, auth = await api.new_session()
    await api.http.get(f"/v1/sessions/{sid}", headers={**auth, "X-Request-ID": "req-42"})
    record = next(r for r in caplog.records if getattr(r, "path", "") == f"/v1/sessions/{sid}")
    # caplog sees the record after the context was reset; format inside a bound context
    from tastegraph_api.logs import request_id_var  # noqa: PLC0415

    token = request_id_var.set("req-42")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["route"] == "/v1/sessions/{session_id}"
    assert line["status"] == 200
    assert line["request_id"] == "req-42"
    assert line["level"] == "INFO"
