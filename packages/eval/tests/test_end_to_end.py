"""End-to-end smoke on the synthetic bundle with the registered strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tastegraph_eval import __main__ as cli
from tastegraph_eval.bundle import synthetic_bundle, write_bundle
from tastegraph_eval.config import Config, parse_config
from tastegraph_eval.report import render_markdown, write_report
from tastegraph_eval.runner import (
    SCHEMA_VERSION,
    _Worker,
    aggregate,
    evaluate,
    evaluate_gates,
    plan,
    run_strategies,
)
from tastegraph_ml import registry

STRATS = ["random", "popularity", "rocchio_mmr"]


def _cfg(**over: Any) -> Config:
    data: dict[str, Any] = {
        "name": "test",
        "label": "unit test",
        "bootstrap_resamples": 200,
        "heldout_pairs": 30,
        "facet_pool": 100,
        "workers": 1,
        "cka_sample": 200,
        "bundle": {"source": "synthetic", "synthetic_n": 500, "synthetic_seed": 1},
        "schedule": {"swipes": 4, "pairs": 4, "grids": 2, "feed": 2, "budgets": [4, 8, 12]},
        "users": {
            "users_per_type": 2,
            "replicates": 2,
            "g1_min_support": 10,
            "g1_min_relevant": 10,
            "dense_kmeans_k": 8,
            "types": {
                "g1_attributes": ["unimodal", "multimodal"],
                "g2_heldout": ["unimodal", "text_persona"],
                "g3_inspace": ["multimodal"],
            },
        },
        "runs": [
            {
                "name": "main",
                "space": "hybrid",
                "strategies": [*STRATS, "not_registered"],
                "headline": True,
            },
            {
                "name": "abl",
                "space": "siglip2",
                "strategies": ["rocchio_mmr", "random"],
                "families": ["g2_heldout"],
                "types": ["unimodal"],
                "users_per_type": 1,
                "replicates": 1,
                "reduced_dim": 8,
                "exploration": 0.9,
                "reference": "main",
                "params": {"rocchio_mmr": {"alpha": 0.5}},
            },
        ],
        "gates": [
            {
                "name": "A>rand",
                "strategy": "rocchio_mmr",
                "baseline": "random",
                "metric": "ndcg@24",
                "family": "g2_heldout",
            },
            {
                "name": "missing",
                "strategy": "bayes_bt_missing",
                "baseline": "random",
                "metric": "ndcg@24",
            },
            {
                "name": "floor",
                "strategy": "rocchio_mmr",
                "metric": "pairwise_accuracy",
                "rule": "mean_ge",
                "threshold": 0.0,
                "family": "g2_heldout",
            },
            {
                "name": "ceiling",
                "strategy": "random",
                "metric": "ndcg@24",
                "rule": "mean_le",
                "threshold": -1.0,
                "family": "g2_heldout",
            },
            {"name": "nometric", "strategy": "random", "metric": "nope", "rule": "mean_ge"},
        ],
    }
    data.update(over)
    return parse_config(data)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return evaluate(_cfg(), command="pytest", workers=1)


def test_report_shape(report: dict[str, Any]) -> None:  # noqa: PLR0915
    # OpenAPI EvalReport provenance fields.
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["command"] == "pytest"
    assert "generated_at" in report
    assert "git_sha" in report
    assert report["n_errors"] == 0
    assert report["strategies"]["main"] == STRATS
    assert report["skipped"]["strategies"] == {"main": ["not_registered"]}
    assert report["bundle"]["synthetic"] is True
    cells = report["cells"]
    keys = {(c["run"], c["strategy"], c["family"], c["user_type"]) for c in cells}
    for s in STRATS:
        for fam, t in [
            ("g1_attributes", "multimodal"),
            ("g2_heldout", "text_persona"),
            ("g3_inspace", "all"),
            ("g2_heldout", "all"),
        ]:
            assert ("main", s, fam, t) in keys
    c = next(
        c
        for c in cells
        if c["strategy"] == "rocchio_mmr"
        and c["user_type"] == "all"
        and c["family"] == "g1_attributes"
        and c["run"] == "main"
    )
    assert c["n_users"] == 4
    assert c["n_sessions"] == 8
    for m in (
        "ndcg@10",
        "ndcg@24",
        "precision@10",
        "precision@24",
        "mean_utility@24",
        "ild@24",
        "pairwise_accuracy",
    ):
        est = c["metrics"][m]
        assert est["ci_low"] <= est["mean"] <= est["ci_high"]
    assert [p["budget"] for p in c["curves"]["ndcg@24"]] == [4, 8, 12]
    assert set(c["interactions_to_threshold"]) == {"precision@10>=0.6", "precision@10>=0.4"}
    assert c["facet_recovery"]["n_users"] == 2
    assert c["calibration"]["n"] > 0
    assert c["calibration"]["ece"] is not None
    assert 0 < c["coverage"] <= 1
    assert c["counts"]["interactions"] == 8 * 12
    g3 = next(x for x in cells if x["family"] == "g3_inspace")
    assert g3["upper_bound"] is True
    abl = [x for x in cells if x["run"] == "abl"]
    assert abl
    assert all(x["space"] == "siglip2" and x["reduced_dim"] == 8 for x in abl)
    # Cross-run ablation diffs (MLR-03): paired on the common user and replicate 0.
    diffs = [a for a in report["ablations"] if a["metric"] == "ndcg@24"]
    assert {(a["run"], a["reference"]) for a in diffs} == {("abl", "main")}
    assert {a["strategy"] for a in diffs} == {"rocchio_mmr", "random"}
    pooled = next(a for a in diffs if a["user_type"] == "all" and a["strategy"] == "rocchio_mmr")
    assert pooled["n"] == 1
    assert pooled["replicates"] == [0]
    assert pooled["n_groups"] == 1
    # Provenance (MLR-06).
    assert len(report["code_hash"]) == 64
    assert len(report["run_key"]) == 64
    assert report["git_dirty"] in (True, False, None)
    assert {"g1_feasible_sets:evaluation", "g1_feasible_sets:tuning"} <= set(report["split_hashes"])
    assert (
        report["split_hashes"]["g1_feasible_sets:evaluation"]
        != report["split_hashes"]["g1_feasible_sets:tuning"]
    )
    # Shared held-out pairs (MLR-11): every strategy of a task scored on the same pair count.
    g2 = [x for x in cells if x["run"] == "main" and x["family"] == "g2_heldout"]
    assert all("pairwise_tie_fraction" in x["metrics"] for x in g2)
    # Holm over the gate family (MLR-09) and cluster CIs on pooled comparisons (MLR-08).
    assert all("holm_p" in g for g in report["gates"])
    pooled_cmp = [x for x in report["comparisons"] if x["user_type"] == "all"]
    assert all("cluster_ci_low" in x for x in pooled_cmp)
    typed_cmp = [x for x in report["comparisons"] if x["user_type"] != "all"]
    assert all("holm_p_types" in x for x in typed_cmp)
    comp = [
        x
        for x in report["comparisons"]
        if x["strategy"] == "rocchio_mmr" and x["baseline"] == "random" and x["metric"] == "ndcg@24"
    ]
    assert comp
    assert all(x["n"] > 0 for x in comp)
    lat = report["latency"]["main"]["rocchio_mmr"]
    for call in ("select_next", "update", "recommend", "profile", "init_state"):
        assert lat[call]["n"] > 0
        assert lat[call]["p95_ms"] >= lat[call]["p50_ms"]
    assert set(report["spaces"]["linear_cka_vs_heldout"]) == {"siglip2", "dinov2", "hybrid"}
    assert report["users"]
    assert all(u["n_users"] > 0 for u in report["users"])


def test_gates(report: dict[str, Any]) -> None:
    by = {g["name"]: g for g in report["gates"]}
    assert by["A>rand"]["status"] in ("pass", "fail")
    assert by["A>rand"]["observed"]["n"] == 4
    assert by["missing"]["status"] == "skipped"
    assert by["floor"]["status"] == "pass"
    assert by["ceiling"]["status"] == "fail"
    assert by["nometric"]["status"] == "skipped"
    # A gate is evaluated from the result, so flipping the observation flips the status.
    fake = {
        "comparisons": [{**c, "ci_low": -1.0} for c in report["comparisons"]],
        "cells": report["cells"],
    }
    flipped = {g["name"]: g for g in evaluate_gates(_cfg(), fake)}
    assert flipped["A>rand"]["status"] == "fail"
    none = {
        "comparisons": [{**c, "ci_low": None} for c in report["comparisons"]],
        "cells": report["cells"],
    }
    assert {g["name"]: g for g in evaluate_gates(_cfg(), none)}["A>rand"]["status"] == "skipped"


def test_deterministic(report: dict[str, Any]) -> None:
    again = evaluate(_cfg(), command="pytest", workers=1)

    def strip(r: dict[str, Any]) -> str:
        r = {k: v for k, v in r.items() if k not in ("generated_at", "timings", "latency")}
        return json.dumps(r, sort_keys=True)

    assert strip(report) == strip(again)


def test_write_report(report: dict[str, Any], tmp_path: Path) -> None:
    paths = write_report(dict(report), tmp_path)
    names = {p.name for p in paths}
    assert {
        "report.json",
        "results.json",
        "RESULTS.md",
        "learning_curves.svg",
        "ndcg_by_family.svg",
        "latency.svg",
        "facet_recovery.svg",
    } <= names
    data = json.loads((tmp_path / "report.json").read_text())
    assert data == json.loads((tmp_path / "results.json").read_text())
    assert data["charts"]
    md = (tmp_path / "RESULTS.md").read_text()
    assert "Quality gates" in md
    assert "upper bound" in md
    assert "Ablations" in md
    assert "not_registered" in md
    svg = (tmp_path / "learning_curves.svg").read_text()
    assert "<svg" in svg
    assert "rocchio_mmr" in svg


def test_markdown_without_optional_blocks(report: dict[str, Any]) -> None:
    r = {
        **report,
        "preliminary": False,
        "config": {
            **report["config"],
            "runs": [{**report["config"]["runs"][0], "headline": False}],
        },
        "ablations": [],
        "skipped": {"strategies": {}, "user_types": []},
    }
    md = render_markdown(r)
    assert "Preliminary" not in md
    assert "Ablations: paired" not in md
    assert "Skipped" not in md


def test_worker_records_strategy_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    bundle = synthetic_bundle(500, seed=1)
    tasks, _ = plan(cfg, bundle)
    worker = _Worker(cfg, bundle)

    class Broken:
        name = "random"

        def init_state(self, *a: Any) -> Any:
            raise RuntimeError("boom")

    monkeypatch.setattr(worker, "strategy", lambda run, name: Broken())
    rows = worker(tasks[0])
    assert all(r["error"] == "RuntimeError: boom" for r in rows)
    agg = aggregate(cfg, bundle, rows)
    assert agg["n_errors"] == len(rows)
    assert agg["cells"] == []


def test_plan_skips_personas_and_counts() -> None:
    cfg = _cfg()
    bundle = synthetic_bundle(500, seed=1)
    nb = type(bundle)(
        ids=bundle.ids,
        embeddings=bundle.embeddings,
        cluster=bundle.cluster,
        attributes=bundle.attributes,
        manifest=bundle.manifest,
        extras={},
    )
    tasks, skipped = plan(cfg, nb)
    assert any(s["user_type"] == "text_persona" for s in skipped["user_types"])
    assert not any(t.user_type == "text_persona" for t in tasks)
    full, _ = plan(cfg, bundle)
    # main: 5 type cells x 2 users x 2 reps; abl: 1 x 1 x 1
    assert len(full) == 5 * 2 * 2 + 1
    assert run_strategies(cfg.run("abl")) == ["rocchio_mmr", "random"]


def test_registry_default_runs_everything() -> None:
    cfg = _cfg(runs=[{"name": "main"}], gates=[])
    assert run_strategies(cfg.run("main")) == list(registry.available())


def test_cli_smoke_with_bundle_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["write-synthetic-bundle", "--out", str(tmp_path / "b"), "-n", "400"]) == 0
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(
        'name = "cli"\nbootstrap_resamples = 100\nheldout_pairs = 20\nfacet_pool = 80\n'
        "cka_sample = 100\ncharts = false\n"
        '[bundle]\nsource = "path"\npath = "/nonexistent"\n'
        "[schedule]\nswipes = 3\npairs = 3\ngrids = 1\nfeed = 1\nbudgets = [4, 8]\n"
        "[users]\nusers_per_type = 1\nreplicates = 1\ng1_min_support = 8\n"
        'g1_min_relevant = 8\ndense_kmeans_k = 6\nfamilies = ["g2_heldout"]\n'
        '[[runs]]\nname = "main"\nstrategies = ["random", "rocchio_mmr"]\n'
        '[[gates]]\nname = "never"\nstrategy = "random"\nmetric = "ndcg@24"\n'
        'rule = "mean_ge"\nthreshold = 2.0\n'
    )
    out = tmp_path / "out"
    args = [
        "run",
        "--config",
        str(cfg_path),
        "--out",
        str(out),
        "--workers",
        "1",
        "--bundle",
        str(tmp_path / "b"),
    ]
    assert cli.main(args) == 0
    assert cli.main([*args, "--strict-gates"]) == 1
    printed = capsys.readouterr().out
    assert "gate [   fail] never" in printed
    data = json.loads((out / "report.json").read_text())
    assert data["bundle"]["source"] == "path"
    assert data["command"].startswith("tastegraph-eval run --config")
    assert data["charts"] == []
    assert cli.main([*args, "--quiet"]) == 0


def test_cli_path_bundle_missing(tmp_path: Path) -> None:
    from tastegraph_eval.bundle import BundleError  # noqa: PLC0415
    from tastegraph_eval.runner import load_bundle_for  # noqa: PLC0415

    cfg = _cfg(bundle={"source": "path", "path": str(tmp_path)})
    with pytest.raises(BundleError):
        load_bundle_for(cfg)
    auto = _cfg(bundle={"source": "auto", "path": str(tmp_path), "synthetic_n": 100})
    assert load_bundle_for(auto)[1]["source"] == "synthetic"
    write_bundle(synthetic_bundle(100, seed=0), tmp_path)
    assert load_bundle_for(auto)[1]["source"] == "path"
