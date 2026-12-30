"""Harness configuration (TOML, checked in under ``packages/eval/configs/``).

Every knob that can change a number is in the config, and the config (plus its SHA-256) is
copied into the report, so a reader can verify which frozen settings produced it (ADR-0007,
"Tuning vs evaluation split").
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tastegraph_ml.defaults import DEFAULT_DIVERSITY

__all__ = [
    "BundleConfig",
    "Config",
    "ConfigError",
    "GateConfig",
    "ResponseConfig",
    "RunConfig",
    "ScheduleConfig",
    "UsersConfig",
    "load_config",
]

FAMILIES: tuple[str, ...] = ("g1_attributes", "g2_heldout", "g3_inspace")
USER_TYPES: tuple[str, ...] = (
    "unimodal",
    "multimodal",
    "text_persona",
    "noisy_05",
    "noisy_10",
    "noisy_20",
    "fatigued",
    "drifting",
    "position_biased",
)
GATE_RULES: tuple[str, ...] = ("diff_ci_low_gt_0", "mean_ge", "mean_le")


class ConfigError(ValueError):
    """The configuration is invalid."""


@dataclass(frozen=True)
class BundleConfig:
    """Where the catalog comes from: ``synthetic`` (in-memory) or a bundle directory."""

    source: str = "synthetic"  # "synthetic" | "path" | "auto" (path if present, else synthetic)
    path: str = "data/derived/eval_bundle"
    projection_version: str | None = None
    synthetic_n: int = 300
    synthetic_seed: int = 0


@dataclass(frozen=True)
class ScheduleConfig:
    """The product's session schedule: Stage 1 swipes, Stage 2 pairs, Stage 3 grids, feed."""

    swipes: int = 10
    pairs: int = 12
    grids: int = 4
    feed: int = 14
    grid_size: int = 9
    budgets: tuple[int, ...] = (5, 10, 20, 30, 40)

    @property
    def total(self) -> int:
        """Interactions in the full schedule."""
        return self.swipes + self.pairs + self.grids + self.feed


@dataclass(frozen=True)
class ResponseConfig:
    """Response-model defaults (ADR-0007, *(Proposed)* values)."""

    g1_tau: float = 0.5
    g1_temperature: float = 0.1
    dense_tau_percentile: float = 85.0
    dense_temperature: float = 0.5
    skip_rate: float = 0.15
    both_rate: float = 0.5
    neither_rate: float = 0.7
    max_grid_picks: int = 4
    fatigue_eps0: float = 0.05
    fatigue_eps_max: float = 0.30
    fatigue_kappa: float = 20.0
    fatigue_temperature_factor: float = 2.0
    drift_lambda: float = 0.7
    drift_window: tuple[int, int] = (15, 25)
    position_bias: float = 0.2


@dataclass(frozen=True)
class UsersConfig:
    """Simulated-user generation."""

    split: str = "evaluation"  # "evaluation" | "tuning"
    root_seed: int = 20261229
    users_per_type: int = 50
    replicates: int = 5
    families: tuple[str, ...] = FAMILIES
    types: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    g1_min_support: int = 30
    g1_min_relevant: int = 30
    g1_dislike_prob: float = 0.3
    g1_max_resamples: int = 200
    dense_relevant_fraction: float = 0.05
    dense_kmeans_k: int = 24
    dense_jitter: float = 0.3
    dense_max_mode_cos: float = 0.5
    # ADR-0007 threat 3 (missing != disliked): "none" treats a missing material / colour /
    # style as no match (the protocol); "knn" imputes it as the majority value of the
    # ``g1_impute_k`` nearest items that have it, in the held-out CLIP space (sensitivity run).
    g1_impute: str = "none"
    g1_impute_k: int = 10
    # Review P3-INT-06: a fresh evaluation-user salt gives users never seen in an earlier run.
    # 0 = the original streams (no salt); any other value is appended to the evaluation users'
    # seed spawn key only, so tuning users are unchanged.
    evaluation_salt: int = 0

    def types_for(self, family: str) -> tuple[str, ...]:
        """The user types generated for ``family``."""
        default = ("unimodal", "multimodal")
        return tuple(self.types.get(family, default))


@dataclass(frozen=True)
class RunConfig:
    """One evaluation run: a space, PCA dim and exploration value over some strategies."""

    name: str
    space: str = "hybrid"
    strategies: tuple[str, ...] = ()  # empty = every registered strategy
    families: tuple[str, ...] = ()  # empty = users.families
    types: tuple[str, ...] = ()  # empty = every configured type of the family
    reduced_dim: int | None = None  # None = as served (bundle PCA, else 64)
    exploration: float | None = None
    users_per_type: int | None = None  # None = users.users_per_type
    replicates: int | None = None
    headline: bool = False
    # Strategy hyperparameters for this run: {strategy: {param: value}} passed to
    # ``registry.create`` (ablations such as grid_pairwise or C's facet prune; tuning split only).
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Ablations: the run this one is compared with (paired on common users and replicates).
    reference: str | None = None


@dataclass(frozen=True)
class GateConfig:
    """A pre-registered quality gate. Never tuned to pass."""

    name: str
    strategy: str
    metric: str
    run: str = "main"
    family: str = "g2_heldout"
    user_type: str = "all"
    baseline: str | None = None
    rule: str = "diff_ci_low_gt_0"
    threshold: float = 0.0
    budget: int | None = None


@dataclass(frozen=True)
class Config:
    """The whole harness configuration."""

    name: str
    label: str
    preliminary: bool
    bundle: BundleConfig
    schedule: ScheduleConfig
    responses: ResponseConfig
    users: UsersConfig
    runs: tuple[RunConfig, ...]
    gates: tuple[GateConfig, ...]
    rec_k: tuple[int, ...] = (10, 24)
    facet_n: int = 20
    facet_theta: float = 0.5
    facet_pool: int = 500
    thresholds: tuple[float, ...] = (0.6, 0.4)
    threshold_metric: str = "precision@10"
    heldout_pairs: int = 200
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 7
    calibration_bins: int = 10
    workers: int = 0  # 0 = min(6, os.cpu_count() - 1)
    # Pause task submission while the 1-minute load average is above this (0 = no limit).
    max_load: float = 16.0
    charts: bool = True
    cka_sample: int = 2000
    # Strategies every other strategy is compared with (paired). random and popularity are
    # always included; more names add head-to-head comparisons (one per unordered pair).
    compare_against: tuple[str, ...] = ("random", "popularity")
    # Review COR-04 / P4-ML-06: recommendation metrics at every checkpoint use the diversity
    # the product serves (``tastegraph_ml.defaults.DEFAULT_DIVERSITY``); each value in
    # ``secondary_diversity`` adds ``<metric>|div=<d>`` curves (e.g. ``ndcg@24|div=0``).
    # Facet recovery and pairwise accuracy keep ``recommend(state, 500, 0)`` (ADR-0007).
    measure_diversity: float = DEFAULT_DIVERSITY
    secondary_diversity: tuple[float, ...] = (0.0,)
    # Review P4-ML-01: the budget the headline metrics, gates, ablations and per-type
    # comparisons are read at (None = the last budget). Pooled comparisons are reported at every
    # budget in ``comparison_budgets`` (empty = every budget), so the full learning curve of
    # each paired difference is in the report.
    headline_budget: int | None = None
    comparison_budgets: tuple[int, ...] = ()
    # Review P4-ML-02: category references (category oracle, liked-category ranker) and the
    # within-category precision lift at every checkpoint.
    category_reference: bool = True
    # ADR-0007 like-rate calibration: {family: [low, high]} band for the realized swipe
    # like-rate of every (run, family, user type) in the report (``like_rate_checks``).
    like_rate_bands: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def headline(self) -> int:
        """The headline budget (``headline_budget`` or the last checkpoint)."""
        return self.headline_budget or self.schedule.budgets[-1]

    @property
    def comparison_grid(self) -> tuple[int, ...]:
        """Budgets of the pooled paired comparisons (always includes the headline)."""
        grid = set(self.comparison_budgets or self.schedule.budgets) | {self.headline}
        return tuple(sorted(grid))

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form (tuples become lists)."""
        out: dict[str, Any] = json.loads(json.dumps(asdict(self)))
        return out

    @property
    def sha256(self) -> str:
        """Hash of the canonical JSON form (recorded in the report)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def run(self, name: str) -> RunConfig:
        """Return the run called ``name``."""
        for r in self.runs:
            if r.name == name:
                return r
        raise ConfigError(f"no run named {name!r}")


def _tuples(data: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    out = dict(data)
    for k in keys:
        if k in out and out[k] is not None:
            out[k] = tuple(out[k])
    return out


def _build[T](cls: type[T], data: Mapping[str, Any], where: str) -> T:
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"[{where}]: {exc}") from None


def _validate(cfg: Config) -> None:
    sched = cfg.schedule
    if any(b < 1 for b in sched.budgets) or list(sched.budgets) != sorted(set(sched.budgets)):
        raise ConfigError("schedule.budgets must be strictly increasing positive ints")
    if sched.budgets[-1] > sched.total:
        raise ConfigError(f"largest budget {sched.budgets[-1]} exceeds schedule {sched.total}")
    for fam in cfg.users.families:
        if fam not in FAMILIES:
            raise ConfigError(f"unknown family {fam!r}")
        for t in cfg.users.types_for(fam):
            if t not in USER_TYPES:
                raise ConfigError(f"unknown user type {t!r}")
            if t == "text_persona" and fam == "g1_attributes":
                raise ConfigError("text_persona users exist only in dense families")
    _validate_runs_gates(cfg)
    _validate_measurement(cfg)


def _validate_measurement(cfg: Config) -> None:
    budgets = cfg.schedule.budgets
    if cfg.headline_budget is not None and cfg.headline_budget not in budgets:
        raise ConfigError(f"headline_budget {cfg.headline_budget} is not in schedule.budgets")
    if any(b not in budgets for b in cfg.comparison_budgets):
        raise ConfigError("comparison_budgets must be a subset of schedule.budgets")
    for d in (cfg.measure_diversity, *cfg.secondary_diversity):
        if isinstance(d, bool) or not isinstance(d, int | float) or not 0.0 <= d <= 1.0:
            raise ConfigError("measure_diversity / secondary_diversity must be in [0, 1]")
    if len(set(cfg.secondary_diversity)) != len(cfg.secondary_diversity) or (
        cfg.measure_diversity in cfg.secondary_diversity
    ):
        raise ConfigError("secondary_diversity must be distinct and differ from measure_diversity")
    for fam, band in cfg.like_rate_bands.items():
        if fam not in FAMILIES:
            raise ConfigError(f"like_rate_bands: unknown family {fam!r}")
        if len(band) != 2 or not 0.0 <= band[0] <= band[1] <= 1.0:
            raise ConfigError(f"like_rate_bands.{fam} must be [low, high] in [0, 1]")
    for g in cfg.gates:
        if g.budget is not None and g.budget not in cfg.comparison_grid:
            raise ConfigError(f"gate {g.name!r}: budget {g.budget} has no comparisons")


def _validate_runs_gates(cfg: Config) -> None:
    if not cfg.runs:
        raise ConfigError("at least one [[runs]] entry is required")
    names = [r.name for r in cfg.runs]
    if len(set(names)) != len(names):
        raise ConfigError("run names must be unique")
    for r in cfg.runs:
        if not isinstance(r.params, dict) or not all(
            isinstance(k, str) and isinstance(v, dict) for k, v in r.params.items()
        ):
            raise ConfigError(f"run {r.name!r}: params must be {{strategy: {{param: value}}}}")
        if r.reference is not None and (r.reference not in names or r.reference == r.name):
            raise ConfigError(f"run {r.name!r}: unknown reference run {r.reference!r}")
        unknown = set(r.params) - set(r.strategies) if r.strategies else set()
        if unknown:
            raise ConfigError(f"run {r.name!r}: params for strategies not in the run {unknown}")
    for g in cfg.gates:
        if g.rule not in GATE_RULES:
            raise ConfigError(f"gate {g.name!r}: unknown rule {g.rule!r}")
        if g.rule == "diff_ci_low_gt_0" and not g.baseline:
            raise ConfigError(f"gate {g.name!r}: rule {g.rule} needs a baseline")
        if g.run not in names:
            raise ConfigError(f"gate {g.name!r}: unknown run {g.run!r}")


def _validate_sources(cfg: Config) -> None:
    if cfg.users.split not in ("evaluation", "tuning"):
        raise ConfigError("users.split must be 'evaluation' or 'tuning'")
    if cfg.users.g1_impute not in ("none", "knn"):
        raise ConfigError("users.g1_impute must be 'none' or 'knn'")
    k = cfg.users.g1_impute_k
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ConfigError("users.g1_impute_k must be an int >= 1")
    salt = cfg.users.evaluation_salt
    if isinstance(salt, bool) or not isinstance(salt, int) or salt < 0:
        raise ConfigError("users.evaluation_salt must be an int >= 0")
    if cfg.bundle.source not in ("synthetic", "path", "auto"):
        raise ConfigError("bundle.source must be synthetic, path or auto")


def parse_config(data: Mapping[str, Any], name: str = "inline") -> Config:
    """Build and validate a :class:`Config` from parsed TOML."""
    users_raw = _tuples(data.get("users", {}), "families")
    types = users_raw.pop("types", {}) or {}
    users = _build(
        UsersConfig, {**users_raw, "types": {k: tuple(v) for k, v in types.items()}}, "users"
    )
    responses = _build(
        ResponseConfig, _tuples(data.get("responses", {}), "drift_window"), "responses"
    )
    top = {
        k: v
        for k, v in data.items()
        if k not in ("bundle", "schedule", "responses", "users", "runs", "gates")
    }
    top = _tuples(
        top, "rec_k", "thresholds", "compare_against", "secondary_diversity", "comparison_budgets"
    )
    if "like_rate_bands" in top:
        try:
            top["like_rate_bands"] = {
                str(k): tuple(float(x) for x in v) for k, v in dict(top["like_rate_bands"]).items()
            }
        except (TypeError, ValueError):
            raise ConfigError("like_rate_bands must map families to [low, high]") from None
    fields = dict(
        name=str(top.pop("name", name)),
        label=str(top.pop("label", name)),
        preliminary=bool(top.pop("preliminary", True)),
        bundle=_build(BundleConfig, data.get("bundle", {}), "bundle"),
        schedule=_build(ScheduleConfig, _tuples(data.get("schedule", {}), "budgets"), "schedule"),
        responses=responses,
        users=users,
        runs=tuple(
            _build(RunConfig, _tuples(r, "strategies", "families", "types"), "runs")
            for r in data.get("runs", [])
        ),
        gates=tuple(_build(GateConfig, g, "gates") for g in data.get("gates", [])),
    )
    cfg = _build(Config, {**fields, **top}, "top level")
    _validate(cfg)
    _validate_sources(cfg)
    return cfg


def load_config(path: Path | str) -> Config:
    """Read and validate a TOML config file."""
    p = Path(path)
    with p.open("rb") as fh:
        data = tomllib.load(fh)
    return parse_config(data, name=p.stem)
