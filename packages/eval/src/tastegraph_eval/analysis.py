"""Committed analysis over a run's checkpoint rows (MLR-03): numbers ANALYSIS.md quotes.

``tastegraph-eval analyze --checkpoint <dir or tasks.jsonl> --out docs/eval/analysis.json``
reads the session rows a run checkpointed and writes:

* ``identical_top_k``: per (run, family) and strategy pair, how many sessions (same user and
  replicate) ended with the **same** final top-K list (``final_rec_rows``, K = 24);
* ``facets``: per (run, strategy, family, user type, hidden modes) the mean / distribution of
  profile facets and of over-segmentation (facets minus modes; MLR-04);
* ``facet_recovery``: per (run, strategy, family) the recovered-mode fraction for (a) every
  multi-mode user (what RESULTS.md reports) and (b) the ``multimodal`` user type only, with
  user-level bootstrap CIs (10,000 resamples, seed 7), so the two populations are never mixed
  up again (MLR-14).

Cross-run ablation diffs and per-type head-to-heads are part of ``report.json`` itself
(``ablations``, ``comparisons``); this module covers what the aggregated report does not.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from tastegraph_eval.stats import bootstrap_mean

__all__ = ["analyze", "load_rows", "write_analysis"]

RESAMPLES = 10_000
SEED = 7
TOP_K = 24


def load_rows(checkpoint: Path | str) -> list[dict[str, Any]]:
    """Every session row of a checkpoint (a ``<config>-<key>`` directory or its tasks.jsonl).

    Only lines of the run key in ``meta.json`` (when present) are read; a later line for the
    same task wins, as in :class:`~tastegraph_eval.checkpoint.Checkpoint`.

    Raises:
        ValueError: The file holds no checkpoint record at all (e.g. a run ``.log`` was
            passed), instead of silently analysing zero rows.
    """
    p = Path(checkpoint)
    path = p / "tasks.jsonl" if p.is_dir() else p
    meta = path.parent / "meta.json"
    key = json.loads(meta.read_text())["run_key"] if meta.exists() else None
    tasks: dict[str, list[dict[str, Any]]] = {}
    records = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or "task_id" not in rec or "rows" not in rec:
                continue
            records += 1
            if key is not None and rec.get("run_key") != key:
                continue
            tasks[str(rec["task_id"])] = list(rec["rows"])
    if records == 0:
        raise ValueError(f"{path}: not a checkpoint (no task records)")
    return [r for rows in tasks.values() for r in rows if "error" not in r]


def _identical(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    lists: dict[tuple[str, str], dict[tuple[str, int], dict[str, tuple[int, ...]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        key = (r["run"], r["family"])
        lists[key][(r["user_id"], r["replicate"])][r["strategy"]] = tuple(
            r["final_rec_rows"][:TOP_K]
        )
    out = []
    for (run, fam), sessions in sorted(lists.items()):
        names = sorted({s for per in sessions.values() for s in per})
        for a, b in combinations(names, 2):
            both = [per for per in sessions.values() if a in per and b in per]
            same = sum(per[a] == per[b] for per in both)
            out.append(
                {
                    "run": run,
                    "family": fam,
                    "strategies": [a, b],
                    "sessions": len(both),
                    "identical": same,
                    "fraction": same / len(both) if both else None,
                }
            )
    return out


def _facets(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[tuple[str, str, str, str, int], list[int]] = defaultdict(list)
    for r in rows:
        acc[(r["run"], r["strategy"], r["family"], r["user_type"], int(r["n_modes"]))].append(
            int(r["final"]["n_profile_facets"])
        )
    out = []
    for (run, strat, fam, utype, modes), facets in sorted(acc.items()):
        arr = np.asarray(facets)
        out.append(
            {
                "run": run,
                "strategy": strat,
                "family": fam,
                "user_type": utype,
                "n_modes": modes,
                "sessions": int(arr.size),
                "profile_facets_mean": float(arr.mean()),
                "oversegmentation_mean": float((arr - modes).mean()),
                "distribution": {str(k): v for k, v in sorted(Counter(facets).items())},
            }
        )
    return out


def _per_user_mean(rows: Iterable[dict[str, Any]], field: str) -> list[float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = r["final"].get(field)
        if v is not None and np.isfinite(v):
            acc[r["user_id"]].append(float(v))
    return [float(np.mean(v)) for _, v in sorted(acc.items())]


def _recovery(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if int(r["n_modes"]) >= 2:
            groups[(r["run"], r["strategy"], r["family"])].append(r)
    out = []
    for (run, strat, fam), grp in sorted(groups.items()):
        typed = [r for r in grp if r["user_type"] == "multimodal"]
        entry: dict[str, Any] = {"run": run, "strategy": strat, "family": fam}
        for label, sel in (("all_multi_mode_users", grp), ("multimodal_type_only", typed)):
            vals = _per_user_mean(sel, "facet_recovered_fraction")
            entry[label] = {
                **bootstrap_mean(vals, RESAMPLES, SEED).to_dict(),
                "user_types": sorted({r["user_type"] for r in sel}),
            }
        out.append(entry)
    return out


def analyze(rows: list[dict[str, Any]], source: str) -> dict[str, Any]:
    """The analysis document for ``rows`` (see the module docstring)."""
    return {
        "source": source,
        "sessions": len(rows),
        "resamples": RESAMPLES,
        "bootstrap_seed": SEED,
        "top_k": TOP_K,
        "identical_top_k": _identical(rows),
        "facets": _facets(rows),
        "facet_recovery": _recovery(rows),
    }


def write_analysis(doc: Mapping[str, Any], out: Path | str) -> Path:
    """Write ``doc`` as indented JSON (parents created)."""
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    return p
