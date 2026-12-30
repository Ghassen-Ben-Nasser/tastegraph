"""The Phase 5 decisions follow mechanically from the committed reports.

ADR-0007 amendment 2026-12-30 (Phase 5): section 3 (tuning rules) and section 4 (served-default
rule). These checks recompute both from ``docs/eval`` and compare them with what the configs,
the API settings and the compose file say, so a default cannot drift from the evidence that
chose it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tastegraph_eval.config import load_config
from tastegraph_eval.phase5_rules import apply_rules, main

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "docs" / "eval"
REPORT = EVAL / "report.json"
ANALYSIS = EVAL / "analysis.json"
TUNING = EVAL / "tuning"
SETTINGS = REPO / "services" / "api" / "src" / "tastegraph_api" / "settings.py"
COMPOSE = REPO / "infra" / "docker-compose.yml"
FULL = REPO / "packages" / "eval" / "configs" / "full.toml"

MARGIN = -0.01

pytestmark = pytest.mark.skipif(
    not (REPORT.exists() and ANALYSIS.exists() and (TUNING / "rules.json").exists()),
    reason="the Phase 5 reports are not committed",
)


def served_default(report: dict[str, Any], analysis: dict[str, Any]) -> str:
    """Section 4 of the Phase 5 amendment, from the report and its analysis."""
    budget = report["config"]["headline_budget"]
    row = [
        c
        for c in report["comparisons"]
        if (c["run"], c["strategy"], c["baseline"], c["family"], c["user_type"], c["metric"])
        == ("main", "hybrid", "bayes_bt", "g2_heldout", "all", "ndcg@24")
        and c["budget"] == budget
    ]
    assert len(row) == 1
    recovery = {
        f["strategy"]: f["multimodal_type_only"]["mean"]
        for f in analysis["facet_recovery"]
        if f["run"] == "main" and f["family"] == "g2_heldout"
    }
    holds = row[0]["ci_low"] > MARGIN and recovery["hybrid"] >= recovery["bayes_bt"]
    return "hybrid" if holds else "bayes_bt"


def _settings_default() -> str:
    m = re.search(r'default_strategy: str = Field\(\s*default="([a-z_]+)"', SETTINGS.read_text())
    assert m, "default_strategy not found in services/api settings"
    return m.group(1)


def _compose_default() -> str:
    m = re.search(
        r"TASTEGRAPH_DEFAULT_STRATEGY: \$\{TASTEGRAPH_DEFAULT_STRATEGY:-([a-z_]+)\}",
        COMPOSE.read_text(),
    )
    assert m, "TASTEGRAPH_DEFAULT_STRATEGY not found in infra/docker-compose.yml"
    return m.group(1)


def test_served_default_is_the_rule_outcome_of_the_committed_report() -> None:
    report = json.loads(REPORT.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    assert report["config"]["headline_budget"] == 23
    outcome = served_default(report, analysis)
    assert _settings_default() == outcome
    assert _compose_default() == outcome


def test_rule_flips_when_the_bound_or_the_recovery_fails() -> None:
    """Mutation guard: the rule reads the bound strictly and needs both conditions."""
    report = json.loads(REPORT.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    budget = report["config"]["headline_budget"]

    def with_low(low: float) -> dict[str, Any]:
        rows = [
            {**c, "ci_low": low}
            if (c["run"], c["strategy"], c["baseline"], c["family"], c["user_type"])
            == ("main", "hybrid", "bayes_bt", "g2_heldout", "all")
            and c["metric"] == "ndcg@24"
            and c["budget"] == budget
            else c
            for c in report["comparisons"]
        ]
        return {**report, "comparisons": rows}

    assert served_default(with_low(MARGIN), analysis) == "bayes_bt"  # equal fails
    worse = {
        **analysis,
        "facet_recovery": [
            {**f, "multimodal_type_only": {**f["multimodal_type_only"], "mean": -1.0}}
            if f["strategy"] == "hybrid"
            else f
            for f in analysis["facet_recovery"]
        ],
    }
    assert served_default(with_low(0.0), worse) == "bayes_bt"


def test_tuning_rules_reproduce_from_the_committed_tuning_report() -> None:
    report = json.loads((TUNING / "report.json").read_text())
    analysis = json.loads((TUNING / "analysis.json").read_text())
    assert apply_rules(report, analysis) == json.loads((TUNING / "rules.json").read_text())


def test_rules_cli_writes_the_same_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(TUNING / "report.json"), str(TUNING / "analysis.json")]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads((TUNING / "rules.json").read_text())
    assert main([]) == 2


def test_rules_refuse_ambiguous_or_off_budget_rows() -> None:
    report = json.loads((TUNING / "report.json").read_text())
    analysis = json.loads((TUNING / "analysis.json").read_text())
    doubled = {**report, "ablations": report["ablations"] + report["ablations"]}
    with pytest.raises(ValueError, match="exactly one row"):
        apply_rules(doubled, analysis)
    off = {**report, "cells": [{**c, "metrics_budget": 40} for c in report["cells"]]}
    with pytest.raises(ValueError, match="budget 23"):
        apply_rules(off, analysis)


def test_rule_l_passes_on_the_tuning_report_the_rules_read() -> None:
    rules = json.loads((TUNING / "rules.json").read_text())
    assert rules["rule_L"]["all_pass"] is True
    first = json.loads((TUNING / "rules_first_pass.json").read_text())
    assert first["rule_L"]["all_pass"] is False  # the reason g1_tau moved (rule L)


def test_own_exploration_runs_match_rule_e() -> None:
    """Rule E: a strategy whose tuned exploration differs from the shared default gets a
    secondary evaluation run at its own value, and only those strategies."""
    rules = json.loads((TUNING / "rules.json").read_text())["rule_E"]
    shared = float(rules["shared_default"])
    differ: dict[float, set[str]] = {}
    for strategy, v in rules["per_strategy"].items():
        if float(v["tuned"]) != shared:
            differ.setdefault(float(v["tuned"]), set()).add(strategy)
    cfg = load_config(FULL)
    secondary = {r.exploration: set(r.strategies) for r in cfg.runs if r.name != "main"}
    assert secondary == differ
    from tastegraph_ml import DEFAULT_EXPLORATION  # noqa: PLC0415

    assert shared == DEFAULT_EXPLORATION


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _section(text: str, heading: str) -> str:
    start = text.index(f"## {heading}")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_eval_readme_quotes_the_committed_reports() -> None:
    """Review N-01: every run key, code hash and count the eval README quotes is the one in the
    committed reports (the README used to describe the sixth run after the seventh landed)."""
    readme = (EVAL / "README.md").read_text(encoding="utf-8")
    full = _section(readme, "Full run (real bundle)")
    smoke_text = _section(readme, "Smoke run (preliminary; synthetic bundle; not results)")
    gates_text = _section(readme, "Quality gates")
    for text, path in [
        (full, REPORT),
        (full, TUNING / "report.json"),
        (smoke_text, EVAL / "smoke" / "report.json"),
    ]:
        rep = json.loads(path.read_text(encoding="utf-8"))
        t = rep["timings"]
        assert f"`{rep['run_key'][:12]}`" in text, path
        assert f"`{rep['code_hash'][:12]}`" in text or path.parent.name == "tuning", path
        assert f"{_fmt_int(t['tasks'])} tasks" in text, path
        assert f"{_fmt_int(t['sessions'])} sessions" in text, path
        assert f"`total={t['total_s']:.1f}s`" in text, path
        assert rep["n_errors"] == 0
        assert "0 errors" in text
    # No run key other than the committed ones is quoted as current.
    keys = set(re.findall(r"(?i)run key `([0-9a-f]{12})`", full + smoke_text))
    committed = {
        json.loads(p.read_text(encoding="utf-8"))["run_key"][:12]
        for p in (REPORT, TUNING / "report.json", EVAL / "smoke" / "report.json")
    }
    assert keys <= committed, keys - committed
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    gates = report["gates"]
    assert f"All {len(gates)} gates pass" in full
    assert all(g["status"] == "pass" for g in gates)
    assert f"`full.toml` has {len(gates)} gates" in gates_text
    assert f"headline\nbudget {report['config']['headline_budget']}" in full
    for g in gates:
        if g["baseline"] == "liked_category":
            assert f"`{g['strategy']}`" in gates_text
    smoke = json.loads((EVAL / "smoke" / "report.json").read_text(encoding="utf-8"))
    # ``headline_budget`` unset means the last checkpoint (``EvalConfig.headline``).
    budget = smoke["config"]["headline_budget"] or smoke["config"]["schedule"]["budgets"][-1]
    diffs = {
        c["strategy"]: c["mean"]
        for c in smoke["comparisons"]
        if c["baseline"] == "popularity"
        and c["family"] == "g2_heldout"
        and c["metric"] == "ndcg@24"
        and c["user_type"] == "all"
        and c["run"] == "main"
        and c["budget"] == budget
    }
    quoted = ", ".join(f"{diffs[s]:.3f}" for s in ("bayes_bt", "multifacet")) + " and "
    assert f"(diffs {quoted}{diffs['hybrid']:.3f};" in smoke_text
    assert f"headline budget {budget}" in smoke_text
