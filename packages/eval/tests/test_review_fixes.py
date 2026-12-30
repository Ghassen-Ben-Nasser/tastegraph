"""Regression tests for the Phase 2 ML / eval review findings (MLR-02 .. MLR-15, P2-COR-06)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tastegraph_eval.bundle import EvalBundle
from tastegraph_eval.config import (
    ConfigError,
    ResponseConfig,
    ScheduleConfig,
    UsersConfig,
    load_config,
    parse_config,
)
from tastegraph_eval.metrics import calibration, pairwise_accuracy_detail
from tastegraph_eval.runner import _Worker, plan
from tastegraph_eval.session import MeasureConfig, run_session
from tastegraph_eval.stats import (
    bootstrap_mean,
    cluster_bootstrap_mean,
    format_p,
    holm,
    paired_comparison,
)
from tastegraph_eval.users import UserFactory, taste_group
from tastegraph_ml import registry
from tastegraph_ml.ledger import DEFAULT_EXPLORATION

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "packages" / "eval" / "configs"


def _session(bundle: EvalBundle, users_cfg: UsersConfig, name: str, user_type: str = "multimodal"):
    f = UserFactory(bundle, users_cfg, ResponseConfig())
    user = f.make("g2_heldout", user_type, 0)
    return run_session(
        registry.create(name),
        bundle.catalog_view("hybrid"),
        user,
        0,
        schedule=ScheduleConfig(swipes=4, pairs=4, grids=2, feed=4, budgets=(6, 14)),
        responses=ResponseConfig(),
        measure=MeasureConfig(facet_pool=80, heldout_pairs=40),
        eval_space=bundle.heldout,
    )


# ----------------------------------------------------------------------- MLR-10 facet groups


def test_single_facet_strategy_has_one_facet_group(
    bundle: EvalBundle, users_cfg: UsersConfig
) -> None:
    """bayes_bt's wildcards no longer form a second 'facet' (was 2 groups in every session)."""
    res = _session(bundle, users_cfg, "bayes_bt")
    assert res.final["n_strategy_facets"] == 1
    assert res.final["n_profile_facets"] == 1
    assert res.final["facet_oversegmentation"] == res.final["n_profile_facets"] - res.n_modes


def test_facet_strategies_group_only_their_facets(
    bundle: EvalBundle, users_cfg: UsersConfig
) -> None:
    res = _session(bundle, users_cfg, "multifacet")
    assert res.final["n_strategy_facets"] <= max(1, res.final["n_profile_facets"])


# ------------------------------------------------------------------- MLR-11 held-out pairs


def test_pairwise_detail_ties_and_ranked_only() -> None:
    utility = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    ranked = [0, 2, 1]
    pairs = np.array([[0, 1], [1, 0], [2, 1], [3, 4], [0, 5]], dtype=np.int64)
    d = pairwise_accuracy_detail(ranked, utility, pairs, 3)
    assert d["tie_fraction"] == pytest.approx(1 / 5)  # (3, 4): both unranked
    assert d["ranked_only"] == pytest.approx(2 / 3)  # (0,1) ok, (1,0) ok, (2,1) wrong
    assert d["accuracy"] == pytest.approx((1 + 1 + 0 + 0.5 + 1) / 5)
    empty = pairwise_accuracy_detail(ranked, utility, np.zeros((0, 2), dtype=np.int64), 3)
    assert empty["ranked_only"] is None
    assert empty["tie_fraction"] is None
    none_ranked = pairwise_accuracy_detail(ranked, utility, np.array([[3, 4]]), 3)
    assert none_ranked["ranked_only"] is None


def test_worker_scores_every_strategy_on_the_same_pairs(
    bundle: EvalBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One pair set per task, drawn from items no strategy of the task has seen."""
    from tastegraph_eval import runner  # noqa: PLC0415

    cfg = _small_cfg()
    worker = _Worker(cfg, bundle)
    tasks, _ = plan(cfg, bundle)
    calls: list[set[int]] = []
    real = runner.heldout_pairs

    def spy(truth: Any, seen: set[int], n: int, seed: int) -> Any:
        calls.append(set(seen))
        return real(truth, seen, n, seed)

    passed: list[Any] = []
    real_finish = runner.finish

    def finish_spy(sess: Any, measure: Any, pairs: Any = None) -> Any:
        passed.append(pairs)
        return real_finish(sess, measure, pairs)

    monkeypatch.setattr(runner, "heldout_pairs", spy)
    monkeypatch.setattr(runner, "finish", finish_spy)
    rows = worker(tasks[0])
    assert len(calls) == 1  # once per task, not once per strategy
    assert len(passed) == 3
    assert all(p is not None and p is passed[0] for p in passed)
    assert passed[0].size > 0
    assert len(rows) == 3
    assert len({r["final"]["n_heldout_pairs"] for r in rows}) == 1
    assert all(r["taste_group"] == rows[0]["taste_group"] for r in rows)


def _small_cfg(**runs: Any) -> Any:
    return parse_config(
        {
            "bootstrap_resamples": 50,
            "heldout_pairs": 30,
            "facet_pool": 60,
            "workers": 1,
            "cka_sample": 100,
            "bundle": {"source": "synthetic", "synthetic_n": 500, "synthetic_seed": 1},
            "schedule": {"swipes": 3, "pairs": 3, "grids": 1, "feed": 3, "budgets": [5, 10]},
            "users": {
                "users_per_type": 1,
                "replicates": 1,
                "g1_min_support": 10,
                "g1_min_relevant": 10,
                "dense_kmeans_k": 8,
                "families": ["g2_heldout"],
                "types": {"g2_heldout": ["multimodal"]},
            },
            "runs": [{"name": "main", "strategies": ["random", "rocchio_mmr", "bayes_bt"], **runs}],
            "gates": [],
        }
    )


# ---------------------------------------------------------------- MLR-12 predictive calib.


def test_predictive_calibration_only_for_probability_scores(
    bundle: EvalBundle, users_cfg: UsersConfig
) -> None:
    b = _session(bundle, users_cfg, "bayes_bt")
    a = _session(bundle, users_cfg, "rocchio_mmr")
    assert a.final["predictive"] is None
    pred = b.final["predictive"]
    assert pred
    assert all(0.0 <= p <= 1.0 and 0.0 <= t <= 1.0 for p, t in pred)


def test_calibration_against_true_probabilities() -> None:
    out = calibration([0.1, 0.15, 0.9], [], 10, targets=[0.1, 0.15, 0.5])
    assert out["ece"] == pytest.approx(0.4 / 3)
    with pytest.raises(ValueError, match="same length"):
        calibration([0.1], [], 10, targets=[0.1, 0.2])


# ------------------------------------------------------------------- MLR-08 / MLR-09 stats


def test_cluster_bootstrap_is_wider_on_clustered_data() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 10)
    effect = rng.normal(0.0, 1.0, 10)[groups]
    x = (effect + rng.normal(0.0, 0.2, groups.size)).tolist()
    labels = [f"g{g}" for g in groups]
    plain = bootstrap_mean(x, 2000, 7)
    clustered = cluster_bootstrap_mean(x, labels, 2000, 7)
    assert clustered.mean == pytest.approx(plain.mean)
    assert (clustered.ci_high - clustered.ci_low) > 2.0 * (plain.ci_high - plain.ci_low)
    # One user per group: the two-stage bootstrap is the plain bootstrap.
    solo = cluster_bootstrap_mean(x, [f"u{i}" for i in range(len(x))], 2000, 7)
    assert (solo.ci_high - solo.ci_low) == pytest.approx(plain.ci_high - plain.ci_low, rel=0.2)
    assert cluster_bootstrap_mean([], [], 10, 0).n == 0
    assert cluster_bootstrap_mean([1.0], ["a"], 10, 0).ci_low == 1.0
    with pytest.raises(ValueError, match="same length"):
        cluster_bootstrap_mean([1.0, 2.0], ["a"], 10, 0)
    pe = paired_comparison(x, [0.0] * len(x), 500, 7, groups=labels)
    d = pe.to_dict()
    assert d["n_groups"] == 10
    assert d["cluster_ci_low"] < d["ci_low"]


def test_holm_and_p_formatting() -> None:
    adj = holm([0.01, 0.04, None, 0.03])
    assert adj[2] is None
    assert adj[0] == pytest.approx(0.03)
    assert adj[3] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)  # monotone step-down
    assert holm([0.6, 0.9]) == [pytest.approx(1.0), pytest.approx(1.0)]
    assert format_p(0.0) == "<1e-4"
    assert format_p(3e-5) == "<1e-4"
    assert format_p(0.01234) == "0.0123"
    assert format_p(None) == "-"


def test_taste_groups(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    f = UserFactory(bundle, users_cfg, ResponseConfig())
    assert taste_group(f.make("g1_attributes", "unimodal", 0)).startswith("g1:")
    assert taste_group(f.make("g2_heldout", "unimodal", 0)).startswith("g2_heldout:cluster")
    assert taste_group(f.make("g2_heldout", "text_persona", 0)).startswith("persona:")


# ---------------------------------------------------------- MLR-02 / MLR-15 configs, P2-COR-06


def test_full_config_has_no_ablations_and_tuning_config_is_tuning_only() -> None:
    full = load_config(CONFIGS / "full.toml")
    # `main`, plus only the pre-registered rule-E secondary run (ADR-0007 Phase 5, P4-ML-03):
    # never an ablation (no `reference`) on evaluation users (MLR-02).
    assert full.runs[0].name == "main"
    assert {r.name for r in full.runs[1:]} <= {"own_exploration", "rocchio_own_exploration"}
    assert all(r.reference is None for r in full.runs)
    assert full.users.split == "evaluation"
    tuning = load_config(CONFIGS / "tuning.toml")
    assert tuning.users.split == "tuning"
    assert len(tuning.runs) > 1
    assert all(r.reference or r.headline for r in tuning.runs)
    assert not tuning.gates  # gates belong to the evaluation protocol only
    # Review P3-INT-02, Phase 5 pre-registration: every run pins its exploration, the
    # non-explore runs at the served default 0.3 (DEFAULT_EXPLORATION), so a re-run cannot
    # silently compare a candidate with itself and every run keys its RNG the same way.
    for r in tuning.runs:
        assert r.exploration is not None, r.name
        if r.name.startswith("explore_"):
            assert r.exploration != DEFAULT_EXPLORATION
        else:
            assert r.exploration == DEFAULT_EXPLORATION, r.name
    # The 9 Phase 2 gates are kept; Phase 5 adds 3 liked-category gates (ADR-0007 amendment).
    assert len(full.gates) == 12
    assert sum(g.baseline == "liked_category" for g in full.gates) == 3


def test_run_params_and_reference_are_validated() -> None:
    with pytest.raises(ConfigError, match="reference"):
        _small_cfg(reference="nope")
    with pytest.raises(ConfigError, match="not in the run"):
        _small_cfg(params={"multifacet": {"min_facet_mass": 1.0}})
    with pytest.raises(ConfigError, match="params must be"):
        _small_cfg(params={"bayes_bt": 3})
    cfg = _small_cfg(params={"bayes_bt": {"grid_pairwise": False}})
    worker = _Worker(cfg, None)  # type: ignore[arg-type]
    strat = worker.strategy(cfg.runs[0], "bayes_bt")
    assert strat.params.grid_pairwise is False  # type: ignore[attr-defined]


# ------------------------------------------------------------------- MLR-07 determinism


_CHILD = """
import json, sys
from tastegraph_eval.bundle import synthetic_bundle
from tastegraph_eval.config import parse_config
from tastegraph_eval.runner import _Worker, plan
cfg = parse_config(json.loads(sys.argv[1]))
bundle = synthetic_bundle(500, seed=1)
tasks, _ = plan(cfg, bundle)
rows = _Worker(cfg, bundle)(tasks[0])
for r in rows:
    r.pop("latency_ms")
print(json.dumps(rows, sort_keys=True))
"""


def test_one_task_is_byte_identical_in_fresh_processes() -> None:
    cfg = _small_cfg().to_dict()
    cfg["runs"][0]["strategies"] = ["bayes_bt", "multifacet", "hybrid"]
    out = [
        subprocess.run(  # noqa: S603 (our own interpreter and script)
            [sys.executable, "-c", _CHILD, json.dumps(cfg)],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        ).stdout
        for _ in range(2)
    ]
    assert out[0]
    assert out[0] == out[1]


# ------------------------------------------------------------------------ MLR-03 analysis


def test_analyze_cli_over_a_checkpoint(tmp_path: Path) -> None:
    from tastegraph_eval.__main__ import main  # noqa: PLC0415
    from tastegraph_eval.analysis import analyze, load_rows  # noqa: PLC0415
    from tastegraph_eval.runner import evaluate  # noqa: PLC0415

    cfg = _small_cfg()
    evaluate(cfg, command="pytest", workers=1, checkpoint_root=tmp_path / "ck")
    (ckdir,) = list((tmp_path / "ck").iterdir())
    rows = load_rows(ckdir)
    assert len(rows) == 3  # one task, three strategies
    doc = analyze(rows, "x")
    pairs = {tuple(d["strategies"]) for d in doc["identical_top_k"]}
    assert ("bayes_bt", "random") in pairs
    assert all(0 <= d["identical"] <= d["sessions"] for d in doc["identical_top_k"])
    assert {f["strategy"] for f in doc["facets"]} == {"random", "rocchio_mmr", "bayes_bt"}
    rec = doc["facet_recovery"]
    assert all({"all_multi_mode_users", "multimodal_type_only"} <= set(e) for e in rec)
    out = tmp_path / "analysis.json"
    assert main(["analyze", "--checkpoint", str(ckdir / "tasks.jsonl"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["sessions"] == 3


def test_ablation_change_labels_are_flat() -> None:
    from tastegraph_eval.report import _param_changes  # noqa: PLC0415

    params = {
        "multifacet": {"merge_quantile": 0.99},
        "hybrid": {"multifacet": {"merge_quantile": 0.99}, "bayes": {"weak_weight": 1.0}},
    }
    assert _param_changes(params) == (
        "weak_weight=1.0 (hybrid); merge_quantile=0.99 (hybrid, multifacet)"
    )
