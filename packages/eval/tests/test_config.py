from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tastegraph_eval.config import ConfigError, load_config, parse_config
from tastegraph_eval.personas import load_personas

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _minimal(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"runs": [{"name": "main"}]}
    data.update(over)
    return data


@pytest.mark.parametrize("name", ["smoke.toml", "full.toml"])
def test_checked_in_configs_parse(name: str) -> None:
    cfg = load_config(CONFIGS / name)
    assert cfg.runs
    assert cfg.gates
    assert cfg.sha256 == load_config(CONFIGS / name).sha256
    assert cfg.run("main").headline
    with pytest.raises(ConfigError):
        cfg.run("nope")


def test_full_config_matches_adr_0007_defaults() -> None:
    cfg = load_config(CONFIGS / "full.toml")
    r = cfg.responses
    # Rule L of the ADR-0007 Phase 5 amendment moved g1_tau one step (0.5 -> 0.4) after the
    # first Phase 5 tuning pass gave G1 unimodal users a swipe like-rate of 0.0955 (< 0.10).
    assert (r.g1_tau, r.g1_temperature) == (0.4, 0.1)
    assert (r.dense_tau_percentile, r.dense_temperature) == (85.0, 0.5)
    assert (r.both_rate, r.neither_rate, r.skip_rate) == (0.5, 0.7, 0.15)
    assert cfg.users.users_per_type >= 50
    assert cfg.users.replicates >= 5
    assert cfg.users.root_seed == 20261229
    # Phase 5 pre-registration (ADR-0007 amendment 2026-12-30, Phase 5): product schedule,
    # headline at the end of Stage 3, served diversity, fresh evaluation users.
    sched = cfg.schedule
    assert (sched.swipes, sched.pairs, sched.grids, sched.feed) == (10, 12, 1, 17)
    assert sched.budgets == (5, 10, 15, 20, 23, 30, 40)
    assert cfg.headline == 23 == sched.swipes + sched.pairs + sched.grids
    assert cfg.measure_diversity == 0.3
    assert cfg.secondary_diversity == (0.0,)
    assert cfg.users.dense_kmeans_k == 48
    assert cfg.users.evaluation_salt == 5
    tuning = load_config(CONFIGS / "tuning.toml")
    assert tuning.schedule == cfg.schedule
    # The tuning study and the evaluation run share one response model (rule L moves both).
    assert tuning.responses == cfg.responses
    assert tuning.headline == cfg.headline
    assert tuning.measure_diversity == cfg.measure_diversity
    assert tuning.users.dense_kmeans_k == cfg.users.dense_kmeans_k
    assert cfg.facet_theta == 0.5
    assert cfg.facet_n == 20
    assert cfg.bootstrap_resamples == 10000


def test_defaults_and_types() -> None:
    cfg = parse_config(_minimal())
    assert cfg.users.types_for("g2_heldout") == ("unimodal", "multimodal")
    assert cfg.schedule.total == 40
    assert cfg.to_dict()["schedule"]["budgets"] == [5, 10, 20, 30, 40]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"schedule": {"budgets": [10, 5]}}, "increasing"),
        ({"schedule": {"budgets": [50]}}, "exceeds"),
        ({"users": {"families": ["g9"]}}, "unknown family"),
        ({"users": {"types": {"g2_heldout": ["weird"]}}}, "unknown user type"),
        ({"users": {"types": {"g1_attributes": ["text_persona"]}}}, "dense"),
        ({"runs": []}, "runs"),
        ({"runs": [{"name": "a"}, {"name": "a"}]}, "unique"),
        ({"gates": [{"name": "g", "strategy": "s", "metric": "m", "rule": "x"}]}, "rule"),
        ({"gates": [{"name": "g", "strategy": "s", "metric": "m"}]}, "baseline"),
        (
            {
                "gates": [
                    {"name": "g", "strategy": "s", "metric": "m", "rule": "mean_ge", "run": "zzz"}
                ]
            },
            "unknown run",
        ),
        ({"users": {"split": "other"}}, "split"),
        ({"bundle": {"source": "ftp"}}, "source"),
        ({"bogus_key": 1}, "top level"),
        ({"users": {"bogus": 1}}, r"\[users\]"),
    ],
)
def test_invalid(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        parse_config(_minimal(**data))


def test_personas_bank(tmp_path: Path) -> None:
    p = load_personas()
    assert len(p) == 40
    assert sum(x["split"] == "tuning" for x in p) == 20
    bad = tmp_path / "p.toml"
    bad.write_text('tuning = ["a"]\n')
    with pytest.raises(ValueError, match="evaluation"):
        load_personas(bad)
    bad.write_text('tuning = ["a"]\nevaluation = ["a"]\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_personas(bad)
    bad.write_text('tuning = [" "]\nevaluation = ["a"]\n')
    with pytest.raises(ValueError, match="non-empty"):
        load_personas(bad)
