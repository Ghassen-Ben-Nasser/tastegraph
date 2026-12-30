"""Phase 2 evaluation-run additions: attribute linear probes and head-to-head comparisons."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tastegraph_eval.config import parse_config
from tastegraph_eval.metrics import linear_probe
from tastegraph_eval.report import render_markdown
from tastegraph_eval.runner import evaluate


def test_linear_probe_separable_vs_noise() -> None:
    rng = np.random.default_rng(0)
    n = 300
    labels: list[str | None] = [("a", "b", "c")[i % 3] for i in range(n)]
    centres = rng.standard_normal((3, 16)) * 4.0
    x = np.stack([centres[i % 3] + rng.standard_normal(16) for i in range(n)])
    r = linear_probe(x, labels)
    assert r is not None
    assert r["classes"] == ["a", "b", "c"]
    assert r["n"] == n
    assert r["accuracy"] > 0.95
    assert r["balanced_accuracy"] > 0.95
    assert r["chance_balanced_accuracy"] == pytest.approx(1 / 3)
    noise = linear_probe(rng.standard_normal((n, 16)), labels)
    assert noise is not None
    assert noise["balanced_accuracy"] < 0.6
    # Majority baseline: 3 balanced classes, so roughly a third.
    assert 0.2 < noise["majority_accuracy"] < 0.45


def test_linear_probe_drops_missing_and_rare_classes() -> None:
    rng = np.random.default_rng(1)
    labels: list[str | None] = ["a"] * 40 + ["b"] * 40 + ["rare"] * 5 + [None] * 15
    x = rng.standard_normal((100, 4))
    r = linear_probe(x, labels, min_class=30)
    assert r is not None
    assert r["classes"] == ["a", "b"]
    assert r["n"] == 80
    assert linear_probe(x, ["a"] * 100) is None
    with pytest.raises(ValueError, match="one label per row"):
        linear_probe(x, labels[:10])


def _cfg(**over: Any) -> Any:
    data: dict[str, Any] = {
        "name": "h2h",
        "bootstrap_resamples": 100,
        "heldout_pairs": 20,
        "facet_pool": 80,
        "workers": 1,
        "cka_sample": 150,
        "charts": False,
        "compare_against": ["random", "popularity", "rocchio_mmr", "bayes_bt"],
        "bundle": {"source": "synthetic", "synthetic_n": 400, "synthetic_seed": 2},
        "schedule": {"swipes": 3, "pairs": 3, "grids": 1, "feed": 1, "budgets": [4, 8]},
        "users": {
            "users_per_type": 2,
            "replicates": 1,
            "g1_min_support": 8,
            "g1_min_relevant": 8,
            "dense_kmeans_k": 6,
            "families": ["g2_heldout"],
            "types": {"g2_heldout": ["unimodal"]},
        },
        "runs": [
            {
                "name": "main",
                "strategies": ["random", "popularity", "rocchio_mmr", "bayes_bt"],
                "headline": True,
            }
        ],
        "gates": [
            {
                "name": "A vs B",
                "strategy": "rocchio_mmr",
                "baseline": "bayes_bt",
                "metric": "ndcg@24",
            }
        ],
    }
    data.update(over)
    return parse_config(data)


@pytest.fixture(scope="module")
def h2h_report() -> dict[str, Any]:
    return evaluate(_cfg(), command="pytest", workers=1)


def test_head_to_head_once_per_pair(h2h_report: dict[str, Any]) -> None:
    pairs = {
        (c["strategy"], c["baseline"])
        for c in h2h_report["comparisons"]
        if c["metric"] == "ndcg@24" and c["user_type"] == "all"
    }
    # Baselines keep both directions (unchanged behaviour); learners appear once, in
    # compare_against order (rocchio_mmr listed before bayes_bt => rocchio_mmr - bayes_bt).
    assert ("rocchio_mmr", "bayes_bt") in pairs
    assert ("bayes_bt", "rocchio_mmr") not in pairs
    assert {("random", "popularity"), ("popularity", "random")} <= pairs
    assert ("bayes_bt", "random") in pairs
    gate = h2h_report["gates"][0]
    assert gate["status"] in ("pass", "fail")
    md = render_markdown(h2h_report)
    assert "Head-to-head paired differences" in md
    assert "| g2_heldout | rocchio_mmr | bayes_bt |" in md


def test_default_compare_against_has_no_head_to_head() -> None:
    cfg = _cfg(compare_against=["random", "popularity"], gates=[])
    assert cfg.compare_against == ("random", "popularity")
    rep = evaluate(cfg, command="pytest", workers=1)
    # Category references (P4-ML-02, Phase 5) are additive rows, not head-to-head strategies.
    assert {c["baseline"] for c in rep["comparisons"]} - {"category_oracle", "liked_category"} == {
        "random",
        "popularity",
    }
    assert "Head-to-head" not in render_markdown(rep)


def test_report_has_linear_probes(h2h_report: dict[str, Any]) -> None:
    probes = h2h_report["spaces"]["linear_probe"]
    assert set(probes) == {"material", "color", "style"}
    for by_space in probes.values():
        assert set(by_space) == {"siglip2", "dinov2", "hybrid", "clip_heldout"}
    md = render_markdown(h2h_report)
    assert "Attribute visibility" in md


# ------------------------------------------------------------------ OpenAPI EvalReport shape

REPO = Path(__file__).resolve().parents[3]


def _eval_report_schema() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    spec = yaml.safe_load((REPO / "docs" / "api" / "openapi.yaml").read_text())
    schema: dict[str, Any] = spec["components"]["schemas"]["EvalReport"]
    return schema


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "integer": (int,),
    "number": (int, float),
    "string": (str,),
    "null": (type(None),),
    "object": (dict,),
    "array": (list,),
    "boolean": (bool,),
}


def _conforms(doc: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """The keywords EvalReport uses: type, required, properties.{type, minimum, format}."""
    errors = [f"missing {k}" for k in schema.get("required", []) if k not in doc]
    if schema.get("additionalProperties") is False:
        errors += [f"extra {k}" for k in doc if k not in schema.get("properties", {})]
    for key, prop in schema.get("properties", {}).items():
        if key not in doc:
            continue
        value = doc[key]
        types = prop.get("type")
        types = [types] if isinstance(types, str) else (types or [])
        if types and not any(
            isinstance(value, _JSON_TYPES[t]) and not (t == "integer" and isinstance(value, bool))
            for t in types
        ):
            errors.append(f"{key}: {value!r} is not {types}")
        if "minimum" in prop and isinstance(value, int | float) and value < prop["minimum"]:
            errors.append(f"{key}: below minimum")
        if prop.get("format") == "date-time" and isinstance(value, str):
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                errors.append(f"{key}: not a date-time")
    return errors


def test_generated_report_conforms_to_openapi(h2h_report: dict[str, Any]) -> None:
    schema = _eval_report_schema()
    doc = json.loads(json.dumps(h2h_report))  # exactly what write_report serializes
    assert _conforms(doc, schema) == []
    assert _conforms({"command": 1}, schema)  # the checker does reject bad documents
    assert _conforms({**doc, "schema_version": 0}, schema)
    assert _conforms({**doc, "generated_at": "yesterday"}, schema)


@pytest.mark.skipif(
    not (REPO / "docs" / "eval" / "report.json").exists(), reason="make eval has not run"
)
def test_committed_report_conforms_and_matches_results() -> None:
    body = (REPO / "docs" / "eval" / "report.json").read_bytes()
    doc = json.loads(body)
    assert _conforms(doc, _eval_report_schema()) == []
    assert (REPO / "docs" / "eval" / "results.json").read_bytes() == body
    assert doc["n_errors"] == 0
    api_schemas = pytest.importorskip("tastegraph_api.schemas")
    model = api_schemas.EvalReport.model_validate(doc)
    assert model.command == doc["command"]
