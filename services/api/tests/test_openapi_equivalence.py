"""The FastAPI-generated OpenAPI is structurally equivalent to ``docs/api/openapi.yaml`` for the
implemented paths.

"Structurally equivalent" means, for every implemented (path, method):

* the operation exists with the same ``operationId``, the same parameters (name, location,
  required) and the same documented status codes;
* the success response references the same component schema;
* every component schema reachable from these operations exists under the same name (object
  and enum schemas; the draft's primitive aliases ``ItemId`` / ``FacetId`` / ``DwellMs`` may be
  inlined) with the same property names, the same ``required`` sets and the same enum / const
  values, recursively. Inline objects of the draft may be named helper schemas in the
  generated document, and ``T | None`` (``anyOf [T, null]``) equals the draft's
  ``type: [T, 'null']`` and a one-value ``enum`` equals ``const``.

* the validation bounds (``minimum`` / ``maximum`` / ``exclusive*``, ``minLength`` /
  ``maxLength``, ``pattern``, ``minItems`` / ``maxItems``) of every property, array and query /
  header / path parameter are equal after resolving ``$ref`` (review COR-07: the TypeScript
  client is generated from the draft, so a bound that only the server knows is a silent drift).

Types, formats and descriptions are not compared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tastegraph_api.main import create_app
from tastegraph_api.settings import Settings

DRAFT: dict[str, Any] = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / "docs" / "api" / "openapi.yaml").read_text()
)

IMPLEMENTED: tuple[tuple[str, str], ...] = (
    ("/v1/sessions", "post"),
    ("/v1/sessions/example", "post"),
    ("/v1/sessions/{session_id}", "get"),
    ("/v1/sessions/{session_id}/next", "get"),
    ("/v1/sessions/{session_id}/events", "post"),
    ("/v1/sessions/{session_id}/journey", "post"),
    ("/v1/sessions/{session_id}/profile", "get"),
    ("/v1/sessions/{session_id}/profile", "patch"),
    ("/v1/sessions/{session_id}/recommendations", "get"),
    ("/v1/sessions/{session_id}/items/{item_id}/explanation", "get"),
    ("/v1/sessions/{session_id}/lab", "get"),
    ("/v1/sessions/{session_id}/lab", "post"),
    ("/v1/sessions/{session_id}/strategy", "put"),
    ("/v1/items/{item_id}", "get"),
    ("/v1/catalog/map", "get"),
    ("/v1/eval/report", "get"),
    ("/v1/health", "get"),
    ("/v1/ready", "get"),
    ("/metrics", "get"),
)

PRIMITIVE_ALIASES = {"ItemId", "FacetId", "DwellMs"}
BOUND_KEYS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
)


def _bounds(node: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """The node's bounds; numbers compared as floats (YAML ``0`` == generated ``0.0``)."""
    return tuple(
        (k, float(node[k]) if isinstance(node[k], int | float) else node[k])
        for k in BOUND_KEYS
        if k in node
    )


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    settings = Settings(media_root=tmp_path_factory.mktemp("media"))
    doc: dict[str, Any] = create_app(settings).openapi()
    return doc


def _resolve(doc: dict[str, Any], node: Any) -> Any:
    """Follow a ``$ref`` (also JSON pointers into properties) within ``doc``."""
    while isinstance(node, dict) and "$ref" in node:
        parts = node["$ref"].removeprefix("#/").split("/")
        target: Any = doc
        for part in parts:
            target = target[part]
        node = target
    return node


def _ref_name(node: Any) -> str | None:
    if isinstance(node, dict) and "$ref" in node:
        return str(node["$ref"]).rsplit("/", 1)[-1]
    return None


def _non_null(options: list[Any]) -> list[Any]:
    return [o for o in options if not (isinstance(o, dict) and o.get("type") == "null")]


def shape(doc: dict[str, Any], node: Any, depth: int = 0) -> Any:  # noqa: PLR0911
    """A comparable structural fingerprint of a schema (see the module docstring)."""
    assert depth < 30, "schema too deep / cyclic"
    node = _resolve(doc, node)
    if not isinstance(node, dict):
        return ("scalar", ())
    if "allOf" in node:
        merged: dict[str, Any] = {"properties": {}, "required": []}
        for raw in node["allOf"]:
            part = _resolve(doc, raw)
            merged["properties"].update(part.get("properties", {}))
            merged["required"] += part.get("required", [])
        return shape(doc, merged, depth + 1)
    for key in ("oneOf", "anyOf"):
        if key in node:
            options = _non_null(node[key])
            if len(options) == 1:
                return shape(doc, options[0], depth + 1)
            disc = node.get("discriminator", {}).get("mapping")
            return (
                "union",
                tuple(sorted(str(shape(doc, o, depth + 1)) for o in options)),
                tuple(sorted(disc)) if disc else None,
            )
    if "enum" in node:
        values = [v for v in node["enum"] if v is not None]
        if len(values) == 1:  # a one-value enum is a const (Pydantic emits Literal["x"] as const)
            return ("const", values[0])
        return ("enum", tuple(sorted(str(v) for v in values)))
    if "const" in node:
        return ("const", node["const"])
    if "properties" in node:
        props = node["properties"]
        return (
            "object",
            tuple(sorted((k, shape(doc, v, depth + 1)) for k, v in props.items())),
            tuple(sorted(node.get("required", []))),
        )
    if node.get("type") == "array" or "items" in node:
        return ("array", shape(doc, node.get("items", {}), depth + 1), _bounds(node))
    return ("scalar", _bounds(node))


def _reachable(doc: dict[str, Any], roots: list[Any]) -> set[str]:
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            name = _ref_name(node)
            ref = str(node.get("$ref", ""))
            in_schemas = ref.startswith("#/components/schemas/")
            if name and in_schemas and "/" not in ref.removeprefix("#/components/schemas/"):
                if name not in seen:
                    seen.add(name)
                    stack.append(doc["components"]["schemas"][name])
                continue
            if name:  # responses / parameters / headers components
                stack.append(_resolve(doc, node))
                continue
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return seen


def _params(doc: dict[str, Any], path: str, method: str) -> set[tuple[str, str, bool, Any]]:
    item = doc["paths"][path]
    params = [*item.get("parameters", []), *item[method].get("parameters", [])]
    out = set()
    for raw in params:
        p = _resolve(doc, raw)
        name = (p["name"].lower(), p["in"], bool(p.get("required", False)))
        out.add((*name, str(shape(doc, p.get("schema", {})))))
    return out


@pytest.mark.parametrize(("path", "method"), IMPLEMENTED)
def test_operation_matches_draft(generated: dict[str, Any], path: str, method: str) -> None:
    assert path in generated["paths"], f"{path} not generated"
    assert method in generated["paths"][path], f"{method.upper()} {path} not generated"
    draft_op = DRAFT["paths"][path][method]
    gen_op = generated["paths"][path][method]
    assert gen_op["operationId"] == draft_op["operationId"]
    assert _params(generated, path, method) == _params(DRAFT, path, method)
    assert set(gen_op["responses"]) == set(draft_op["responses"])
    for code, raw in draft_op["responses"].items():
        draft_resp = _resolve(DRAFT, raw)
        for media, content in draft_resp.get("content", {}).items():
            gen_content = _resolve(generated, gen_op["responses"][code])["content"]
            assert media in gen_content, (path, method, code, media)
            draft_name = _ref_name(content.get("schema"))
            if draft_name:
                assert _ref_name(gen_content[media]["schema"]) == draft_name, (path, code)


def test_every_draft_operation_is_implemented(generated: dict[str, Any]) -> None:
    draft_ops = {
        (path, method)
        for path, item in DRAFT["paths"].items()
        for method in item
        if method in {"get", "post", "put", "patch", "delete"}
    }
    assert draft_ops == set(IMPLEMENTED)
    generated_ops = {
        (path, method)
        for path, item in generated["paths"].items()
        for method in item
        if method in {"get", "post", "put", "patch", "delete"}
    }
    assert generated_ops == draft_ops


def test_reachable_schemas_are_structurally_equivalent(generated: dict[str, Any]) -> None:
    roots = [DRAFT["paths"][p][m] for p, m in IMPLEMENTED] + [
        DRAFT["paths"][p].get("parameters", []) for p, _ in IMPLEMENTED
    ]
    names = _reachable(DRAFT, roots) - PRIMITIVE_ALIASES
    assert {
        "Session",
        "Selection",
        "EventAccepted",
        "Recommendations",
        "TasteProfile",
        "Explanation",
        "LabState",
        "LabComparison",
        "StrategySwitched",
        "CatalogMap",
        "ClusterSummary",
        "EvalReport",
    } <= names
    gen_schemas = generated["components"]["schemas"]
    missing = sorted(names - set(gen_schemas))
    assert not missing, f"schemas missing from the generated document: {missing}"
    diffs = [
        name
        for name in sorted(names)
        if shape(DRAFT, DRAFT["components"]["schemas"][name]) != shape(generated, gen_schemas[name])
    ]
    assert not diffs, f"structurally different schemas: {diffs}"


def test_enums_match_exactly(generated: dict[str, Any]) -> None:
    for name in ("StrategyName", "InteractionMode", "EmbeddingModelName", "SelectionSlot"):
        assert (
            generated["components"]["schemas"][name]["enum"]
            == (DRAFT["components"]["schemas"][name]["enum"])
        )


def test_generated_document_has_no_fastapi_default_error_schemas(
    generated: dict[str, Any],
) -> None:
    schemas = generated["components"]["schemas"]
    assert "HTTPValidationError" not in schemas
    assert "ValidationError" not in schemas
    assert "Problem" in schemas
