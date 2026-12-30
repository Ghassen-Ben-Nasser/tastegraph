"""Plan, execute (in parallel) and aggregate an evaluation.

Execution unit: one ``(run, family, user type, user index, replicate)`` task. A worker builds
the user once and runs **every** strategy of the run on it, so all strategies face the same
hidden taste and (by common random numbers) the same answers to the same items.

Workers are spawned processes with BLAS pinned to one thread (``OMP_NUM_THREADS`` and friends
are set before numpy is imported in the child), so parallelism is across users only.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tastegraph_eval import __version__
from tastegraph_eval.bundle import (
    HELDOUT_SPACE,
    EvalBundle,
    find_bundle,
    load_bundle,
    synthetic_bundle,
)
from tastegraph_eval.checkpoint import Checkpoint, code_hash, run_key, task_id
from tastegraph_eval.config import Config, RunConfig, parse_config
from tastegraph_eval.metrics import calibration, catalog_coverage, linear_cka, linear_probe
from tastegraph_eval.metrics import interactions_to_threshold as itt
from tastegraph_eval.session import MeasureConfig, finish, heldout_pairs, simulate
from tastegraph_eval.stats import bootstrap_mean, holm, paired_comparison
from tastegraph_eval.users import SimUser, UserFactory, item_tokens, taste_group
from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.protocol import Strategy

__all__ = [
    "BLAS_ENV",
    "MAX_DEFAULT_WORKERS",
    "SCHEMA_VERSION",
    "Task",
    "aggregate",
    "default_workers",
    "evaluate",
    "execute",
    "load_bundle_for",
    "open_checkpoint",
    "plan",
    "wait_for_load",
]

SCHEMA_VERSION = 2  # 2: provenance (code_hash, run_key, git_dirty, split_hashes), MLR-03..14
BLAS_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
BASELINES = ("random", "popularity")
PROBE_FIELDS = ("material", "color", "style")
COMPARISON_METRICS = ("ndcg@24", "precision@24", "ndcg@10", "precision@10")
# Review P4-ML-02: each strategy is also compared, on the same sessions, with the category-only
# references computed from that session (``session`` module docstring).
CATEGORY_REFERENCES = ("category_oracle", "liked_category")
CATEGORY_REFERENCE_METRICS = ("ndcg@24", "precision@10")
ALL_TYPES = "all"
# Default process cap: the dev machine (12 cores, shared with other projects) became
# unresponsive at 11 workers; 6 keeps the load average well under its core count.
MAX_DEFAULT_WORKERS = 6
# Simulated users cached per worker (replicates of one user reuse it); bounded for memory.
USER_CACHE = 256


@dataclass(frozen=True)
class Task:
    """One unit of work: every strategy of ``run`` on one (user, replicate)."""

    run: str
    family: str
    user_type: str
    index: int
    replicate: int


# --------------------------------------------------------------------------------- bundle


def load_bundle_for(cfg: Config) -> tuple[EvalBundle, dict[str, Any]]:
    """Load the bundle named by ``cfg.bundle``; return it with a provenance record."""
    b = cfg.bundle
    if b.source in ("path", "auto"):
        try:
            path = find_bundle(b.path, b.projection_version)
        except ValueError:
            if b.source == "path":
                raise
        else:
            bundle = load_bundle(path)
            return bundle, {"source": "path", "path": str(path), "manifest": bundle.manifest}
    bundle = synthetic_bundle(b.synthetic_n, seed=b.synthetic_seed)
    return bundle, {"source": "synthetic", "path": None, "manifest": bundle.manifest}


# ----------------------------------------------------------------------------------- plan


def _run_types(cfg: Config, run: RunConfig, family: str, factory: UserFactory) -> list[str]:
    types = list(cfg.users.types_for(family))
    if run.types:
        types = [t for t in types if t in run.types]
    if "text_persona" in types and (family != "g2_heldout" or factory.personas() is None):
        types.remove("text_persona")
    return types


def plan(cfg: Config, bundle: EvalBundle) -> tuple[list[Task], dict[str, Any]]:
    """Enumerate the tasks of every run; also return what was skipped and why."""
    tasks: list[Task] = []
    skipped: dict[str, Any] = {"strategies": {}, "user_types": []}
    registered = set(registry.available())
    for run in cfg.runs:
        for name in run.strategies:
            if name not in registered:
                skipped["strategies"].setdefault(run.name, []).append(name)
        factory = UserFactory(bundle, cfg.users, cfg.responses, space=run.space)
        families = run.families or cfg.users.families
        n_users = run.users_per_type or cfg.users.users_per_type
        reps = run.replicates or cfg.users.replicates
        for family in families:
            types = _run_types(cfg, run, family, factory)
            for t in cfg.users.types_for(family):
                if t not in types and (not run.types or t in run.types):
                    skipped["user_types"].append(
                        {
                            "run": run.name,
                            "family": family,
                            "user_type": t,
                            "reason": "bundle has no persona text embeddings",
                        }
                    )
            for t in types:
                for i in range(n_users):
                    for r in range(reps):
                        tasks.append(Task(run.name, family, t, i, r))
    return tasks, skipped


def run_strategies(run: RunConfig) -> list[str]:
    """The registered strategies a run evaluates (all registered when the run names none)."""
    registered = registry.available()
    if not run.strategies:
        return list(registered)
    return [s for s in run.strategies if s in registered]


# ---------------------------------------------------------------------------------- worker


class _Worker:
    def __init__(self, cfg: Config, bundle: EvalBundle) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.views: dict[tuple[str, int | None], CatalogView] = {}
        self.factories: dict[str, UserFactory] = {}
        self.strategies: dict[tuple[str, str], Strategy[Any]] = {}
        self.users: dict[tuple[str, str, str, int], SimUser] = {}
        self.measure = MeasureConfig(
            rec_k=cfg.rec_k,
            facet_n=cfg.facet_n,
            facet_theta=cfg.facet_theta,
            facet_pool=cfg.facet_pool,
            heldout_pairs=cfg.heldout_pairs,
            diversity=cfg.measure_diversity,
            secondary_diversity=cfg.secondary_diversity,
            category_reference=cfg.category_reference,
        )

    def view(self, run: RunConfig) -> CatalogView:
        key = (run.space, run.reduced_dim)
        if key not in self.views:
            self.views[key] = self.bundle.catalog_view(run.space, reduced_dim=run.reduced_dim)
        return self.views[key]

    def user(self, run: RunConfig, task: Task) -> SimUser:
        space = run.space if task.family == "g3_inspace" else "-"
        key = (space, task.family, task.user_type, task.index)
        if key not in self.users:
            if len(self.users) >= USER_CACHE:
                self.users.pop(next(iter(self.users)))
            if run.space not in self.factories:
                self.factories[run.space] = UserFactory(
                    self.bundle, self.cfg.users, self.cfg.responses, space=run.space
                )
            self.users[key] = self.factories[run.space].make(
                task.family, task.user_type, task.index
            )
        return self.users[key]

    def strategy(self, run: RunConfig, name: str) -> Strategy[Any]:
        key = (run.name, name)
        if key not in self.strategies:
            self.strategies[key] = registry.create(name, **run.params.get(name, {}))
        return self.strategies[key]

    def __call__(self, task: Task) -> list[dict[str, Any]]:
        run = self.cfg.run(task.run)
        view = self.view(run)
        user = self.user(run, task)
        out: list[dict[str, Any]] = []
        done: list[tuple[str, Any]] = []
        for name in run_strategies(run):
            try:
                sess = simulate(
                    self.strategy(run, name),
                    view,
                    user,
                    task.replicate,
                    schedule=self.cfg.schedule,
                    responses=self.cfg.responses,
                    measure=self.measure,
                    eval_space=self.bundle.heldout,
                    exploration=run.exploration,
                )
            except Exception as exc:  # recorded honestly in the report, never hidden
                out.append(self._error(task, name, user, exc))
                continue
            done.append((name, sess))
        # One held-out pair set per task, from items no strategy of the task has seen, so the
        # pairwise metric is paired across strategies (MLR-11).
        seen: set[int] = set().union(*(sess.seen for _, sess in done)) if done else set()
        pairs = (
            heldout_pairs(
                user.final_truth(), seen, self.measure.heldout_pairs, done[0][1].responder.seed
            )
            if done
            else None
        )
        group = taste_group(user)
        for name, sess in done:
            try:
                res = finish(sess, self.measure, pairs)
            except Exception as exc:  # pragma: no cover (defensive, as above)
                out.append(self._error(task, name, user, exc))
                continue
            row = asdict(res)
            row["run"] = task.run
            row["resamples"] = user.resamples
            row["taste_group"] = group
            out.append(row)
        return out

    @staticmethod
    def _error(task: Task, name: str, user: SimUser, exc: Exception) -> dict[str, Any]:
        return {
            "run": task.run,
            "strategy": name,
            "user_id": user.user_id,
            "replicate": task.replicate,
            "error": f"{type(exc).__name__}: {exc}",
        }


_WORKER: _Worker | None = None


def _init_worker(cfg_dict: dict[str, Any], bundle_path: str | None) -> None:  # pragma: no cover
    global _WORKER  # noqa: PLW0603 (one worker object per process)
    for k, v in BLAS_ENV.items():
        os.environ[k] = v
    cfg = parse_config(cfg_dict)
    bundle = load_bundle(bundle_path) if bundle_path else load_bundle_for(cfg)[0]
    _WORKER = _Worker(cfg, bundle)


def _work(task: Task) -> list[dict[str, Any]]:  # pragma: no cover (runs in a subprocess)
    if _WORKER is None:
        raise RuntimeError("worker not initialized")
    return _WORKER(task)


def _log(msg: str) -> None:
    # Flushed: a detached run's log file must show progress while it runs.
    print(msg, flush=True)


def _tid(task: Task) -> str:
    return task_id(task.run, task.family, task.user_type, task.index, task.replicate)


def wait_for_load(
    max_load: float | None,
    log: Callable[[str], None],
    *,
    poll_s: float = 10.0,
    loadavg: Callable[[], tuple[float, float, float]] = os.getloadavg,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Block while the 1-minute load average exceeds ``max_load``; return seconds waited."""
    if not max_load or max_load <= 0:
        return 0.0
    waited = 0.0
    warned = False
    while (load := loadavg()[0]) > max_load:
        if not warned:
            log(f"  load {load:.1f} > {max_load:g}: pausing task submission")
            warned = True
        sleep(poll_s)
        waited += poll_s
    if warned:
        log(f"  load {load:.1f}: resuming after {waited:.0f}s")
    return waited


class _Progress:
    def __init__(self, total: int, already: int, enabled: bool, log: Callable[[str], None]):
        self.total = total
        self.done = already
        self.already = already
        self.enabled = enabled
        self.log = log
        self.t0 = time.perf_counter()
        self.every = max(1, total // 50)

    def tick(self) -> None:
        self.done += 1
        if not self.enabled or (self.done % self.every and self.done != self.total):
            return
        el = time.perf_counter() - self.t0
        new = self.done - self.already
        rate = new / el if el > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
        self.log(
            f"  [{stamp}] {self.done}/{self.total} tasks  {rate:.2f} task/s  "
            f"eta {eta / 60:.1f} min  load {os.getloadavg()[0]:.1f}"
        )


def execute(
    cfg: Config,
    bundle: EvalBundle,
    tasks: Sequence[Task],
    *,
    workers: int,
    bundle_path: str | None,
    progress: bool = False,
    checkpoint: Checkpoint | None = None,
    max_load: float | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ``tasks``; ``workers <= 1`` runs in-process (tests, coverage).

    With a ``checkpoint`` every finished task is appended to it at once, tasks it already holds
    are skipped, and the returned rows are read back from it (so resumed and uninterrupted runs
    aggregate identical rows). ``max_load`` pauses task submission while the 1-minute load
    average is above it.
    """
    log = log or _log
    done: dict[str, list[dict[str, Any]]] = {}
    if checkpoint is not None:
        checkpoint.repair()
        done = checkpoint.load()
    planned = {_tid(t) for t in tasks}
    todo = [t for t in tasks if _tid(t) not in done]
    already = len(planned & set(done))
    if checkpoint is not None and progress:
        log(f"  checkpoint {checkpoint.path}: {already} done, {len(todo)} to run")
    prog = _Progress(len(tasks), already, progress, log)
    fresh: dict[str, list[dict[str, Any]]] = {}

    def finish(task: Task, rows: list[dict[str, Any]]) -> None:
        if checkpoint is not None:
            checkpoint.append(_tid(task), rows)
        else:
            fresh[_tid(task)] = rows
        prog.tick()

    if workers <= 1:
        worker = _Worker(cfg, bundle)
        for task in todo:
            wait_for_load(max_load, log)
            finish(task, worker(task))
    elif todo:  # pragma: no cover (exercised by the CLI runs)
        _execute_pool(cfg, todo, workers, bundle_path, max_load, log, finish)
    if checkpoint is not None:
        done = checkpoint.load()
        return [r for t in tasks for r in done.get(_tid(t), [])]
    return [r for t in tasks for r in fresh.get(_tid(t), [])]


def _execute_pool(  # pragma: no cover (subprocess pool; exercised by the CLI runs)  # noqa: PLR0917
    cfg: Config,
    todo: Sequence[Task],
    workers: int,
    bundle_path: str | None,
    max_load: float | None,
    log: Callable[[str], None],
    finish: Callable[[Task, list[dict[str, Any]]], None],
) -> None:
    for k, v in BLAS_ENV.items():
        os.environ.setdefault(k, v)
    ctx = mp.get_context("spawn")
    in_flight: dict[int, tuple[Task, Any]] = {}
    max_in_flight = workers * 2
    with ctx.Pool(workers, initializer=_init_worker, initargs=(cfg.to_dict(), bundle_path)) as pool:
        queue = list(todo)
        queue.reverse()
        n = 0
        while queue or in_flight:
            while queue and len(in_flight) < max_in_flight:
                wait_for_load(max_load, log)
                task = queue.pop()
                in_flight[n] = (task, pool.apply_async(_work, (task,)))
                n += 1
            ready = [j for j, (_, res) in in_flight.items() if res.ready()]
            if not ready:
                time.sleep(0.05)
                continue
            for j in sorted(ready):
                task, res = in_flight.pop(j)
                finish(task, res.get())  # re-raises a worker crash; finished tasks are saved


# ------------------------------------------------------------------------------ aggregate


def _per_user(rows: Iterable[dict[str, Any]], value: Any) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None and np.isfinite(v):
            acc[r["user_id"]].append(float(v))
    return {u: float(np.mean(v)) for u, v in sorted(acc.items()) if v}


def _pct(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


class _Aggregator:
    def __init__(self, cfg: Config, n_items: int) -> None:
        self.cfg = cfg
        self.n_items = n_items
        self.b_final = cfg.bootstrap_resamples
        self.b_curve = min(cfg.bootstrap_resamples, 1000)
        self.seed = cfg.bootstrap_seed

    def est(self, per_user: Mapping[str, float], curve: bool = False) -> dict[str, Any]:
        b = self.b_curve if curve else self.b_final
        return bootstrap_mean(list(per_user.values()), b, self.seed).to_dict()

    def cell(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        cfg = self.cfg
        budgets = list(cfg.schedule.budgets)
        metric_names = sorted(rows[0]["curve"])
        # Review P4-ML-01: ``metrics`` are read at the pre-registered headline budget.
        last = budgets.index(cfg.headline)

        def at(name: str, j: int) -> Any:
            return lambda r: r["curve"][name][j] if j < len(r["curve"][name]) else None

        metrics: dict[str, Any] = {m: self.est(_per_user(rows, at(m, last))) for m in metric_names}
        for m in ("pairwise_accuracy", "pairwise_accuracy_ranked_only", "pairwise_tie_fraction"):
            metrics[m] = self.est(_per_user(rows, lambda r, m=m: r["final"].get(m)))
        curves = {
            m: [
                {"budget": b, **self.est(_per_user(rows, at(m, j)), curve=True)}
                for j, b in enumerate(budgets)
            ]
            for m in metric_names
        }
        thresholds: dict[str, Any] = {}
        for thr in cfg.thresholds:
            key = f"{cfg.threshold_metric}>={thr:g}"

            def reach(r: dict[str, Any], thr: float = thr) -> int | None:
                return itt(r["budgets"], r["curve"][cfg.threshold_metric], thr)

            thresholds[key] = {
                "reached_fraction": self.est(
                    _per_user(rows, lambda r, f=reach: 0.0 if f(r) is None else 1.0)
                ),
                "interactions_censored_mean": self.est(
                    _per_user(rows, lambda r, f=reach: f(r) or budgets[-1])
                ),
                "censored_at": budgets[-1],
            }
        multi = [r for r in rows if r["n_modes"] >= 2]
        facet = None
        if multi:
            facet = {
                "n_users": len({r["user_id"] for r in multi}),
                "recovered_fraction": self.est(
                    _per_user(multi, lambda r: r["final"]["facet_recovered_fraction"])
                ),
                "matched_precision": self.est(
                    _per_user(multi, lambda r: r["final"]["facet_matched_precision"])
                ),
                "strategy_facets_mean": float(
                    np.mean([r["final"]["n_strategy_facets"] for r in multi])
                ),
            }
        overseg = [
            r["final"]["facet_oversegmentation"]
            for r in rows
            if "facet_oversegmentation" in r["final"]
        ]
        segmentation = (
            {
                "profile_facets_mean": float(
                    np.mean([r["final"]["n_profile_facets"] for r in rows])
                ),
                "oversegmentation_mean": float(np.mean(overseg)),
                "oversegmentation_distribution": {
                    str(k): int(v) for k, v in sorted(Counter(int(o) for o in overseg).items())
                },
            }
            if overseg
            else None
        )
        pred = [tuple(p) for r in rows for p in (r["final"].get("predictive") or [])]
        predictive = None
        if pred:
            pp = np.asarray([p[0] for p in pred], dtype=np.float64)
            pt = np.asarray([p[1] for p in pred], dtype=np.float64)
            rel = calibration(pp.tolist(), [], cfg.calibration_bins, targets=pt.tolist())
            predictive = {
                "n": int(pp.size),
                # Expected Brier score against a Bernoulli(p_true) outcome:
                # E[(s - Y)^2] = (s - p)^2 + p (1 - p).
                "expected_brier": float(np.mean((pp - pt) ** 2 + pt * (1.0 - pt))),
                "mse_vs_true_probability": float(np.mean((pp - pt) ** 2)),
                "ece": rel["ece"],
                "bins": rel["bins"],
            }
        pairs = [tuple(p) for r in rows for p in r["final"]["calibration"]]
        calib = (
            calibration([p[0] for p in pairs], [bool(p[1]) for p in pairs], cfg.calibration_bins)
            if pairs
            else None
        )
        counts: dict[str, int] = defaultdict(int)
        for r in rows:
            for k, v in r["counts"].items():
                counts[k] += int(v)
        return {
            "n_users": len({r["user_id"] for r in rows}),
            "n_sessions": len(rows),
            "metrics_budget": cfg.headline,
            "metrics": metrics,
            "curves": curves,
            "interactions_to_threshold": thresholds,
            "facet_recovery": facet,
            "facet_segmentation": segmentation,
            "calibration": calib,
            "predictive_calibration": predictive,
            "coverage": catalog_coverage([r["final_rec_rows"] for r in rows], self.n_items),
            "counts": dict(sorted(counts.items())),
        }


def _latency(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for call, vals in r["latency_ms"].items():
            by[call].extend(vals)
            if call.startswith("select_next:"):
                by["select_next"].extend(vals)
    return {
        call: {
            "n": len(v),
            "p50_ms": _pct(v, 50),
            "p95_ms": _pct(v, 95),
            "mean_ms": float(np.mean(v)) if v else None,
        }
        for call, v in sorted(by.items())
    }


def _user_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Truth-level numbers are strategy-independent: take each user's first session.
    first: dict[str, dict[str, Any]] = {}
    for r in rows:
        first.setdefault(r["user_id"], r)
    sizes = [u["final"]["relevant_size"] for u in first.values()]
    shares = [
        float(u["final"]["relevant_top_category_share"])
        for u in first.values()
        if u["final"].get("relevant_top_category_share") is not None
        and np.isfinite(u["final"]["relevant_top_category_share"])
    ]
    rates = [u["final"]["random_like_rate"] for u in first.values()]
    swipe = [
        r["final"]["swipe_like_rate"] for r in rows if np.isfinite(r["final"]["swipe_like_rate"])
    ]
    return {
        "n_users": len(first),
        "relevant_size": {"min": min(sizes), "median": _pct(sizes, 50), "max": max(sizes)}
        if sizes
        else None,
        "random_item_like_probability_mean": float(np.mean(rates)) if rates else None,
        # Review P4-ML-02: how concentrated a user's hidden relevant set is in one category.
        "relevant_top_category_share_median": _pct(shares, 50),
        "realized_swipe_like_rate_mean": float(np.mean(swipe)) if swipe else None,
        "g1_resamples_total": int(sum(u.get("resamples", 0) for u in first.values()))
        if first and next(iter(first.values()))["family"] == "g1_attributes"
        else None,
    }


def aggregate(cfg: Config, bundle: EvalBundle, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Turn session rows into the report's ``cells``, ``comparisons``, ``latency`` etc."""
    ok = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]
    ok.sort(
        key=lambda r: (
            r["run"],
            r["family"],
            r["user_type"],
            r["user_id"],
            r["replicate"],
            r["strategy"],
        )
    )
    agg = _Aggregator(cfg, bundle.size)
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        groups[(r["run"], r["strategy"], r["family"], r["user_type"])].append(r)
        groups[(r["run"], r["strategy"], r["family"], ALL_TYPES)].append(r)
    cells = []
    for (run_name, strat, fam, utype), grp in sorted(groups.items()):
        run = cfg.run(run_name)
        cells.append(
            {
                "run": run_name,
                "space": run.space,
                "reduced_dim": run.reduced_dim,
                "exploration": run.exploration,
                "strategy": strat,
                "family": fam,
                "user_type": utype,
                "upper_bound": fam == "g3_inspace",
                **agg.cell(grp),
            }
        )
    comparisons = _comparisons(cfg, groups)
    ablations = _ablations(cfg, groups)
    latency = {
        run.name: {
            s: _latency([r for r in ok if r["run"] == run.name and r["strategy"] == s])
            for s in sorted({r["strategy"] for r in ok if r["run"] == run.name})
        }
        for run in cfg.runs
    }
    diag_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        diag_groups[(r["run"], r["family"], r["user_type"])].append(r)
    users = [
        {"run": k[0], "family": k[1], "user_type": k[2], **_user_diagnostics(v)}
        for k, v in sorted(diag_groups.items())
    ]
    return {
        "cells": cells,
        "like_rate_checks": like_rate_checks(cfg, users),
        "comparisons": comparisons,
        "ablations": ablations,
        "latency": latency,
        "users": users,
        "errors": [
            {k: e[k] for k in ("run", "strategy", "user_id", "replicate", "error")}
            for e in errors[:50]
        ],
        "n_errors": len(errors),
    }


def like_rate_checks(cfg: Config, users: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """ADR-0007 like-rate calibration: is each (run, family, user type)'s realized swipe
    like-rate inside the pre-registered ``like_rate_bands`` band of its family?

    ``status`` is ``pass`` / ``fail``, or ``skipped`` without a realized rate. Families without
    a band are not checked.
    """
    out = []
    for u in users:
        band = cfg.like_rate_bands.get(u["family"])
        if band is None:
            continue
        rate = u.get("realized_swipe_like_rate_mean")
        status = "skipped" if rate is None else ("pass" if band[0] <= rate <= band[1] else "fail")
        out.append(
            {
                "run": u["run"],
                "family": u["family"],
                "user_type": u["user_type"],
                "low": band[0],
                "high": band[1],
                "realized_swipe_like_rate_mean": rate,
                "status": status,
            }
        )
    return out


def _final_value(metric: str, last: int) -> Callable[[dict[str, Any]], Any]:
    def val(r: dict[str, Any]) -> Any:
        c = r["curve"][metric]
        return c[last] if last < len(c) else None

    return val


def _groups_of(rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    return {r["user_id"]: str(r.get("taste_group") or f"user:{r['user_id']}") for r in rows}


def _paired(
    cfg: Config,
    a: Mapping[str, float],
    b: Mapping[str, float],
    group_of: Mapping[str, str] | None,
) -> dict[str, Any]:
    common = sorted(set(a) & set(b))
    pe = paired_comparison(
        [a[u] for u in common],
        [b[u] for u in common],
        cfg.bootstrap_resamples,
        cfg.bootstrap_seed,
        groups=[group_of[u] for u in common] if group_of is not None else None,
    )
    return pe.to_dict()


def _comparisons(
    cfg: Config, groups: Mapping[tuple[str, str, str, str], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Paired comparisons. Per-type rows at the headline budget; pooled (``all``) rows at every
    budget of ``cfg.comparison_grid`` (review P4-ML-01: the full learning curve of each
    difference). Headline-budget rows come first. Cluster CIs for every row (P4-ML-07)."""
    out = []
    budgets = list(cfg.schedule.budgets)
    head = cfg.headline
    order = [head, *(b for b in cfg.comparison_grid if b != head)]
    extra = [b for b in cfg.compare_against if b not in BASELINES]
    for budget in order:
        j = budgets.index(budget)
        for (run_name, strat, fam, utype), grp in sorted(groups.items()):
            if budget != head and utype != ALL_TYPES:
                continue
            group_of = _groups_of(grp)
            for base in (*BASELINES, *extra):
                if strat == base or (run_name, base, fam, utype) not in groups:
                    continue
                # Head-to-head comparisons between non-baseline strategies are reported once
                # per unordered pair (the reverse is the negated difference).
                if base in extra and strat in extra and extra.index(strat) > extra.index(base):
                    continue
                bgrp = groups[(run_name, base, fam, utype)]
                for metric in COMPARISON_METRICS:
                    if metric not in grp[0]["curve"]:
                        continue
                    val = _final_value(metric, j)
                    out.append(
                        _row(run_name, strat, base, fam, utype, metric, budget)
                        | _paired(cfg, _per_user(grp, val), _per_user(bgrp, val), group_of)
                    )
            for ref in CATEGORY_REFERENCES:
                for metric in CATEGORY_REFERENCE_METRICS:
                    key = f"{ref}:{metric}"
                    if key not in grp[0]["curve"] or metric not in grp[0]["curve"]:
                        continue
                    out.append(
                        _row(run_name, strat, ref, fam, utype, metric, budget)
                        | _paired(
                            cfg,
                            _per_user(grp, _final_value(metric, j)),
                            _per_user(grp, _final_value(key, j)),
                            group_of,
                        )
                    )
    _holm_by_type(out)
    return out


def _row(  # noqa: PLR0917 (the identity fields of a comparison row)
    run: str, strategy: str, baseline: str, family: str, user_type: str, metric: str, budget: int
) -> dict[str, Any]:
    return {
        "run": run,
        "strategy": strategy,
        "baseline": baseline,
        "family": family,
        "user_type": user_type,
        "metric": metric,
        "budget": budget,
        "upper_bound": family == "g3_inspace",
    }


def _holm_by_type(comparisons: list[dict[str, Any]]) -> None:
    """Holm-adjust each per-type family: one (run, strategy, baseline, family, metric) across
    its user types ("all" excluded), stored as ``holm_p_types`` (MLR-09)."""
    fams: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for c in comparisons:
        if c["user_type"] != ALL_TYPES:  # per-type rows exist at the headline budget only
            key = (c["run"], c["strategy"], c["baseline"], c["family"], c["metric"])
            fams[key].append(c)
    for members in fams.values():
        for c, p in zip(members, holm([c["wilcoxon_p"] for c in members]), strict=True):
            c["holm_p_types"] = p
            c["types_in_family"] = len(members)


def _ablations(
    cfg: Config, groups: Mapping[tuple[str, str, str, str], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Cross-run paired differences: each run with a ``reference`` minus that run, per
    (strategy, family, user type, metric), on users and replicates common to both (MLR-03)."""
    out = []
    last = list(cfg.schedule.budgets).index(cfg.headline)
    for run in cfg.runs:
        if run.reference is None:
            continue
        for (run_name, strat, fam, utype), grp in sorted(groups.items()):
            ref = groups.get((run.reference, strat, fam, utype))
            if run_name != run.name or ref is None:
                continue
            reps = {(r["user_id"], r["replicate"]) for r in grp} & {
                (r["user_id"], r["replicate"]) for r in ref
            }
            mine = [r for r in grp if (r["user_id"], r["replicate"]) in reps]
            theirs = [r for r in ref if (r["user_id"], r["replicate"]) in reps]
            group_of = _groups_of(mine)
            for metric in COMPARISON_METRICS:
                if metric not in grp[0]["curve"]:
                    continue
                val = _final_value(metric, last)
                out.append(
                    {
                        "run": run.name,
                        "reference": run.reference,
                        "strategy": strat,
                        "family": fam,
                        "user_type": utype,
                        "metric": metric,
                        "budget": cfg.headline,
                        "replicates": sorted({r for _, r in reps}),
                        **_paired(cfg, _per_user(mine, val), _per_user(theirs, val), group_of),
                    }
                )
    return out


# ---------------------------------------------------------------------------------- gates


def evaluate_gates(cfg: Config, result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Evaluate every pre-registered gate against the aggregated result (pass/fail/skipped)."""
    out = []
    for g in cfg.gates:
        rec: dict[str, Any] = {**asdict(g), "status": "skipped", "observed": None, "reason": None}
        if g.rule == "diff_ci_low_gt_0":
            match = [
                c
                for c in result["comparisons"]
                if (
                    c["run"],
                    c["strategy"],
                    c["baseline"],
                    c["family"],
                    c["user_type"],
                    c["metric"],
                    c["budget"],
                )
                == (
                    g.run,
                    g.strategy,
                    g.baseline,
                    g.family,
                    g.user_type,
                    g.metric,
                    g.budget or cfg.headline,
                )
            ]
            if not match:
                rec["reason"] = "strategy, baseline or cell not evaluated in this run"
            else:
                c = match[0]
                rec["observed"] = {
                    k: c.get(k)
                    for k in (
                        "mean",
                        "ci_low",
                        "ci_high",
                        "n",
                        "wilcoxon_p",
                        "cluster_ci_low",
                        "cluster_ci_high",
                        "n_groups",
                    )
                }
                if c["ci_low"] is None:
                    rec["reason"] = "no paired users"
                else:
                    rec["status"] = "pass" if c["ci_low"] > 0 else "fail"
        else:
            cells = [
                c
                for c in result["cells"]
                if (c["run"], c["strategy"], c["family"], c["user_type"])
                == (g.run, g.strategy, g.family, g.user_type)
            ]
            est = cells[0]["metrics"].get(g.metric) if cells else None
            if not est or est["mean"] is None:
                rec["reason"] = "strategy or metric not evaluated in this run"
            else:
                rec["observed"] = est
                ok = (
                    est["mean"] >= g.threshold
                    if g.rule == "mean_ge"
                    else est["mean"] <= g.threshold
                )
                rec["status"] = "pass" if ok else "fail"
        out.append(rec)
    # The gates are one pre-registered family: Holm-adjust their Wilcoxon p-values (MLR-09).
    raw = [(rec.get("observed") or {}).get("wilcoxon_p") for rec in out]
    for rec, adj in zip(out, holm(raw), strict=True):
        rec["holm_p"] = adj
    return out


# ------------------------------------------------------------------------------- evaluate


def git_dirty(repo: Path | None = None) -> bool | None:
    """True if the working tree has uncommitted changes (``git status --porcelain``)."""
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=repo,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(res.stdout.strip())


def split_hashes(bundle: EvalBundle, cfg: Config) -> dict[str, str]:
    """sha256 of every tuning / evaluation split the users are drawn from (MLR-06).

    G1 feasible constraint sets, the dense seed-cluster splits of each dense family, and the
    persona prompt split. A changed hash means a different population of simulated users.
    """
    factory = UserFactory(bundle, cfg.users, cfg.responses, space=cfg.runs[0].space)
    out: dict[str, str] = {}

    def h(obj: Any) -> str:
        blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.sha256(blob).hexdigest()

    feasible = factory.attribute_index.feasible
    for split in ("evaluation", "tuning"):
        out[f"g1_feasible_sets:{split}"] = h(sorted(list(s) for s in feasible.get(split, [])))
    for fam in ("g2_heldout", "g3_inspace"):
        clusters = factory.dense_space(fam).clusters
        for split in ("evaluation", "tuning"):
            out[f"{fam}_seed_clusters:{split}"] = h(
                [sorted(int(i) for i in c) for c in clusters.get(split, [])]
            )
    personas = bundle.manifest.get("personas") or []
    for split in ("evaluation", "tuning"):
        out[f"personas:{split}"] = h(
            sorted(p["prompt"] for p in personas if p.get("split") == split)
        )
    return out


def git_sha(repo: Path | None = None) -> str | None:
    """The current git commit, or None outside a repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=repo,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None


def _space_diagnostics(bundle: EvalBundle, sample: int) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(bundle.size, size=min(sample, bundle.size), replace=False))
    held = bundle.heldout[idx]
    return {
        "linear_cka_vs_heldout": {
            s: linear_cka(bundle.embeddings[s][idx], held)
            for s in sorted(bundle.embeddings)
            if s != HELDOUT_SPACE
        },
        "cka_sample": int(idx.size),
        "linear_probe": _probes(bundle),
    }


def _probes(bundle: EvalBundle) -> dict[str, dict[str, Any]]:
    """ADR-0007 threat 2: k-fold linear-probe accuracy of each G1 attribute, per space
    (the held-out CLIP space included), using the same tokens G1 users are built from."""
    tokens = [item_tokens(a) for a in bundle.attributes]
    out: dict[str, dict[str, Any]] = {}
    for f in PROBE_FIELDS:
        labels = [
            next((t.split("=", 1)[1] for t in ts if t.startswith(f + "=")), None) for ts in tokens
        ]
        out[f] = {s: linear_probe(bundle.embeddings[s], labels) for s in sorted(bundle.embeddings)}
    return out


def default_workers(cfg: Config, cpu_count: int | None = None) -> int:
    """``cfg.workers`` when set, else ``min(MAX_DEFAULT_WORKERS, cpus - 1)``."""
    if cfg.workers:
        return cfg.workers
    return max(1, min(MAX_DEFAULT_WORKERS, (cpu_count or os.cpu_count() or 2) - 1))


def open_checkpoint(
    cfg: Config, bundle: EvalBundle, root: Path | str, code: str | None = None
) -> Checkpoint:
    """The checkpoint of this (config, bundle, code) combination under ``root``.

    ``code`` is the code hash to key on (default: hashed now); :func:`evaluate` passes the one
    it took at the start of the run, so the report's ``run_key`` is the checkpoint's key.
    """
    key = run_key(cfg.to_dict(), bundle.manifest, code if code is not None else code_hash())
    meta = {
        "config_name": cfg.name,
        "config_sha256": cfg.sha256,
        "projection_version": bundle.manifest.get("projection_version"),
        "harness_version": __version__,
        "git_sha": git_sha(),
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    return Checkpoint.open(root, cfg.name, key, meta)


def evaluate(
    cfg: Config,
    *,
    command: str,
    workers: int | None = None,
    progress: bool = False,
    checkpoint_root: Path | str | None = None,
    max_load: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the whole evaluation described by ``cfg`` and return the report dict.

    ``checkpoint_root`` makes the run resumable (see :mod:`tastegraph_eval.checkpoint`);
    ``max_load`` overrides ``cfg.max_load``; ``limit`` runs only an evenly spaced sample of
    that many tasks (throughput probes; the report is then marked preliminary).
    """
    t0 = time.perf_counter()
    bundle, bundle_info = load_bundle_for(cfg)
    tasks, skipped = plan(cfg, bundle)
    planned_tasks = len(tasks)
    if limit is not None and 0 < limit < len(tasks):
        step = len(tasks) / limit
        tasks = [tasks[int(i * step)] for i in range(limit)]
    n_workers = workers if workers is not None else default_workers(cfg)
    # Review P3-INT-01: provenance is taken once, at the start, before any task runs. The code
    # that produced the rows is the code at this point (spawned workers import it once); if the
    # tree changes during the run, the report says so instead of quoting the end state.
    code = code_hash()
    key = run_key(cfg.to_dict(), bundle.manifest, code)
    ckpt = open_checkpoint(cfg, bundle, checkpoint_root, code) if checkpoint_root else None
    t1 = time.perf_counter()
    rows = execute(
        cfg,
        bundle,
        tasks,
        workers=n_workers,
        bundle_path=bundle_info["path"],
        progress=progress,
        checkpoint=ckpt,
        max_load=cfg.max_load if max_load is None else max_load,
    )
    t2 = time.perf_counter()
    result = aggregate(cfg, bundle, rows)
    result["gates"] = evaluate_gates(cfg, result)
    t3 = time.perf_counter()
    strategies = {run.name: run_strategies(run) for run in cfg.runs}
    code_end = code_hash()
    drift: dict[str, Any] = {"code_changed_during_run": code_end != code}
    if code_end != code:
        drift["code_hash_end"] = code_end
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "code_hash": code,
        "run_key": key,
        **drift,
        "split_hashes": split_hashes(bundle, cfg),
        "harness_version": __version__,
        "label": cfg.label if len(tasks) == planned_tasks else f"{cfg.label} [sample]",
        "preliminary": cfg.preliminary or len(tasks) != planned_tasks,
        "config_name": cfg.name,
        "config_sha256": cfg.sha256,
        "config": cfg.to_dict(),
        "bundle": {
            **bundle_info,
            "n_items": bundle.size,
            "synthetic": bool(bundle.manifest.get("synthetic", False)),
        },
        "families": {
            "g1_attributes": {
                "label": "G1 attribute users (metadata, cross-space)",
                "headline": True,
            },
            "g2_heldout": {"label": "G2 held-out CLIP B/32 users", "headline": True},
            "g3_inspace": {"label": "G3 in-space users — upper bound only", "headline": False},
        },
        "strategies": strategies,
        "registered_strategies": list(registry.available()),
        "skipped": skipped,
        "spaces": _space_diagnostics(bundle, cfg.cka_sample),
        "timings": {
            "plan_s": t1 - t0,
            "simulate_s": t2 - t1,
            "aggregate_s": t3 - t2,
            "total_s": t3 - t0,
            "workers": n_workers,
            "tasks": len(tasks),
            "planned_tasks": planned_tasks,
            "sessions": len(rows),
            "checkpoint": str(ckpt.path) if ckpt else None,
            "max_load": cfg.max_load if max_load is None else max_load,
        },
        **result,
    }
