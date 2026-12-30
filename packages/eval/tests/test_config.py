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
    assert (r.g1_tau, r.g1_temperature) == (0.5, 0.1)
    assert (r.dense_tau_percentile, r.dense_temperature) == (85.0, 0.5)
    assert (r.both_rate, r.neither_rate, r.skip_rate) == (0.5, 0.7, 0.15)
    assert cfg.users.users_per_type >= 50
    assert cfg.users.replicates >= 5
    assert cfg.users.root_seed == 20261229
    assert cfg.schedule.budgets == (5, 10, 20, 30, 40)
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
