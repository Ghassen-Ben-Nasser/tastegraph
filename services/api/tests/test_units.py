"""Pure unit tests: token bucket, settings parsing, image payloads, tokens, problem bodies."""

from __future__ import annotations

import pytest

from tastegraph_api.catalog_store import build_image, media_url
from tastegraph_api.ratelimit import TokenBucketLimiter
from tastegraph_api.security import hash_token, new_resume_token, request_hash, tokens_match
from tastegraph_api.settings import Settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_token_bucket_allows_burst_then_refills() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(rate=2.0, burst=3, clock=clock)
    assert [limiter.hit("a").allowed for _ in range(4)] == [True, True, True, False]
    denied = limiter.hit("a")
    assert not denied.allowed
    assert denied.retry_after_s == 1
    assert limiter.hit("b").allowed  # independent bucket per key
    clock.now = 0.5  # +1 token
    assert limiter.hit("a").allowed
    assert not limiter.hit("a").allowed
    clock.now = 100.0  # refills up to burst, not beyond
    assert [limiter.hit("a").allowed for _ in range(4)] == [True, True, True, False]


def test_token_bucket_memory_is_bounded() -> None:
    limiter = TokenBucketLimiter(rate=1.0, burst=1, max_keys=10, clock=FakeClock())
    for i in range(100):
        limiter.hit(f"ip-{i}")
    assert len(limiter._buckets) == 10


def test_token_bucket_rejects_bad_config() -> None:
    with pytest.raises(ValueError, match="rate"):
        TokenBucketLimiter(rate=0, burst=1)


def test_settings_parse_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASTEGRAPH_DATABASE_URL", "postgres://u:p@db:5432/x")
    monkeypatch.setenv("TASTEGRAPH_CORS_ORIGINS", "http://a.test/, http://b.test")
    monkeypatch.setenv("TASTEGRAPH_STAGE_TARGETS", "swipe=8,grid=2")
    monkeypatch.setenv("TASTEGRAPH_EMBEDDING_SPACES", "siglip2-base=m/one")
    settings = Settings()
    assert settings.database_url == "postgresql+asyncpg://u:p@db:5432/x"
    assert settings.cors_origin_list == ["http://a.test", "http://b.test"]
    assert settings.stage_target_map == {"swipe": 8, "pair": 12, "grid": 2}
    assert settings.embedding_space_map == {"siglip2-base": "m/one"}
    assert settings.default_strategy == "hybrid"  # Phase 5 served default (ADR-0007)


def test_compose_default_strategy_matches_settings() -> None:
    """Review RV3-02: the compose default and the settings default cannot drift apart."""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    compose = (Path(__file__).resolve().parents[3] / "infra" / "docker-compose.yml").read_text()
    found = re.findall(
        r"TASTEGRAPH_DEFAULT_STRATEGY: \$\{TASTEGRAPH_DEFAULT_STRATEGY:-([a-z_]+)\}", compose
    )
    assert found, "TASTEGRAPH_DEFAULT_STRATEGY not found in infra/docker-compose.yml"
    assert set(found) == {Settings.model_fields["default_strategy"].default}


def test_compose_default_embedding_matches_settings() -> None:
    """Phase 6 (P6C-12): outside compose the API serves the space that was evaluated (hybrid)."""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    compose = (Path(__file__).resolve().parents[3] / "infra" / "docker-compose.yml").read_text()
    found = re.findall(
        r"TASTEGRAPH_DEFAULT_EMBEDDING: \$\{TASTEGRAPH_DEFAULT_EMBEDDING:-([a-z0-9_-]+)\}", compose
    )
    assert found, "TASTEGRAPH_DEFAULT_EMBEDDING not found in infra/docker-compose.yml"
    default = Settings.model_fields["default_embedding"].default
    assert set(found) == {default} == {"hybrid"}
    assert default in Settings().embedding_space_map


def test_settings_reject_bad_stage_targets() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        _ = Settings(stage_targets="feed=3").stage_target_map
    with pytest.raises(ValueError, match="key=value"):
        Settings(stage_targets="swipe")


def test_media_url_join_and_absolute() -> None:
    assert media_url("http://m/media/", "/img/a/1.webp") == "http://m/media/img/a/1.webp"
    assert media_url("http://m", "https://cdn/x.webp") == "https://cdn/x.webp"


def test_build_image_prefers_largest_webp_and_skips_bad_variants() -> None:
    image = build_image(
        title="Walnut chair",
        category="lounge_chair",
        width=256,
        height=200,
        storage_key="img/abc/orig.jpg",
        variants=[
            {"format": "webp", "width": 160, "height": 125, "key": "img/abc/160.webp"},
            {"format": "avif", "width": 256, "height": 200, "key": "img/abc/256.avif"},
            {"format": "webp", "width": 256, "height": 200, "url": "img/abc/256.webp"},
            {"format": "gif", "width": 256, "height": 200, "key": "x.gif"},
            {"format": "webp", "width": 0, "height": 200, "key": "bad.webp"},
            "not-a-dict",
        ],
        blur_data_url="data:image/webp;base64,AAAA",
        media_base_url="http://localhost:8000/media",
    )
    assert image.url == "http://localhost:8000/media/img/abc/256.webp"
    assert (image.width, image.height) == (256, 200)
    assert image.alt == "Lounge chair: Walnut chair"
    assert [(v.format, v.width) for v in image.variants] == [
        ("webp", 160),
        ("avif", 256),
        ("webp", 256),
    ]
    assert image.blur_data_url == "data:image/webp;base64,AAAA"


def test_build_image_without_variants_falls_back_to_storage_key() -> None:
    image = build_image(
        title="t",
        category="lamp",
        width=None,
        height=None,
        storage_key="img/k/orig.jpg",
        variants=None,
        blur_data_url=None,
        media_base_url="http://m",
    )
    assert image.url == "http://m/img/k/orig.jpg"
    assert image.variants == []


def test_tokens_are_random_and_only_hashes_compare() -> None:
    a, b = new_resume_token(), new_resume_token()
    assert a != b
    assert a.startswith("tg_rt_")
    assert len(a) >= 32
    assert len(hash_token(a)) == 32
    assert tokens_match(a, hash_token(a))
    assert not tokens_match(b, hash_token(a))


def test_request_hash_is_canonical() -> None:
    assert request_hash({"b": 1, "a": [1, 2]}) == request_hash({"a": [1, 2], "b": 1})
    assert request_hash({"a": 1}) != request_hash({"a": 2})
