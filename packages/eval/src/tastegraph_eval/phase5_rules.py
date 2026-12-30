"""Apply the ADR-0007 Phase 5 tuning rules (amendment section 3) mechanically.

Usage::

    uv run python -m tastegraph_eval.phase5_rules docs/eval/tuning/report.json \
        docs/eval/tuning/analysis.json > docs/eval/tuning/rules.json

Inputs are the tuning ``report.json`` and its ``tastegraph-eval analyze`` output. Every rule
reads the ``ablations`` rows ``run - reference`` with ``user_type = all`` at budget 23.
"Improves" means a paired 95% CI lower bound above 0; "non-inferior" means above -0.01. Facet
recovery is ``analysis.json`` ``multimodal_type_only.mean`` (G2, session end). Each rule
compares its candidates with ``tune_base`` alone (``space_hybrid_w0.5`` for the w re-mixes).
The output records every candidate's deciding numbers and the adopted value, or ``None``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = ["BUDGET", "NON_INFERIORITY", "apply_rules", "main"]

BUDGET = 23
NON_INFERIORITY = -0.01
G1, G2 = "g1_attributes", "g2_heldout"
LEARNERS = ("rocchio_mmr", "bayes_bt", "multifacet", "hybrid")
EXPLORATIONS = ("0.1", "0.5", "0.9")

Row = dict[str, Any]


def _one(rows: list[Row], what: object) -> Row:
    if len(rows) != 1:
        raise ValueError(f"expected exactly one row for {what}, found {len(rows)}")
    return rows[0]


def _short(a: Mapping[str, Any]) -> dict[str, Any]:
    return {k: a[k] for k in ("mean", "ci_low", "ci_high", "n")}


def _argbest(
    keys: Sequence[str], score: Callable[[str], float], *, low: bool = False
) -> str | None:
    if not keys:
        return None
    return min(keys, key=score) if low else max(keys, key=score)


def _key(table: Mapping[str, Any], *path: str) -> Callable[[str], float]:
    """Score of candidate ``k``: ``table[k][path[0]][path[1]]...`` as a float."""

    def score(k: str) -> float:
        v: Any = table[k]
        for p in path:
            v = v[p]
        return float(v)

    return score


class _Reader:
    def __init__(self, report: Mapping[str, Any], analysis: Mapping[str, Any]) -> None:
        self.report = report
        self.analysis = analysis

    def abl(self, run: str, strat: str, fam: str, ref: str | None = None) -> Row:
        rows = [
            a
            for a in self.report["ablations"]
            if (a["run"], a["strategy"], a["family"], a["user_type"], a["metric"])
            == (run, strat, fam, "all", "ndcg@24")
            and a["budget"] == BUDGET
            and (ref is None or a["reference"] == ref)
        ]
        return _one(rows, (run, strat, fam, ref))

    def cell(self, run: str, strat: str, fam: str) -> Row:
        rows = [
            c
            for c in self.report["cells"]
            if (c["run"], c["strategy"], c["family"], c["user_type"]) == (run, strat, fam, "all")
        ]
        c = _one(rows, (run, strat, fam))
        if c["metrics_budget"] != BUDGET:
            raise ValueError(f"cell {run}/{strat}/{fam} is not read at budget {BUDGET}")
        return c

    def recovery(self, run: str, strat: str) -> float:
        rows = [
            f
            for f in self.analysis["facet_recovery"]
            if (f["run"], f["strategy"], f["family"]) == (run, strat, G2)
        ]
        return float(_one(rows, (run, strat))["multimodal_type_only"]["mean"])


def _rule_l(report: Mapping[str, Any]) -> dict[str, Any]:
    checks = [
        c
        for c in report["like_rate_checks"]
        if c["run"] == "tune_base" and c["user_type"] in ("unimodal", "multimodal")
    ]
    return {
        "checks": [
            {k: c[k] for k in ("family", "user_type", "realized_swipe_like_rate_mean", "status")}
            for c in checks
        ],
        "all_pass": bool(checks) and all(c["status"] == "pass" for c in checks),
    }


def _rule_e(r: _Reader) -> dict[str, Any]:
    per: dict[str, Any] = {}
    for s in LEARNERS:
        base_ild = r.cell("tune_base", s, G2)["metrics"]["ild@24"]["mean"]
        faceted = s in ("multifacet", "hybrid")
        base_rec = r.recovery("tune_base", s) if faceted else None
        cands: dict[str, Any] = {}
        for e in EXPLORATIONS:
            run = f"explore_{e}"
            a = r.abl(run, s, G2)
            ild = r.cell(run, s, G2)["metrics"]["ild@24"]["mean"]
            rec = r.recovery(run, s) if faceted else None
            ok_a = a["ci_low"] > 0
            ok_b = base_rec is None or (rec is not None and rec >= base_rec - 0.05)
            ok_c = ild >= 0.9 * base_ild
            cands[e] = {
                "delta_g2": _short(a),
                "a": ok_a,
                "b": ok_b,
                "c": ok_c,
                "ild": ild,
                "ild_base": base_ild,
                "recovery": rec,
                "recovery_base": base_rec,
                "qualifies": ok_a and ok_b and ok_c,
            }
        q = [e for e in cands if cands[e]["qualifies"]]
        per[s] = {
            "candidates": cands,
            "tuned": _argbest(q, _key(cands, "delta_g2", "mean")) or "0.3",
        }
    both = [
        e
        for e in EXPLORATIONS
        if per["bayes_bt"]["candidates"][e]["qualifies"]
        and per["hybrid"]["candidates"][e]["qualifies"]
    ]

    def avg(e: str) -> float:
        return (
            float(
                per["bayes_bt"]["candidates"][e]["delta_g2"]["mean"]
                + per["hybrid"]["candidates"][e]["delta_g2"]["mean"]
            )
            / 2
        )

    return {"per_strategy": per, "shared_default": _argbest(both, avg) or "0.3"}


def _rule_a(r: _Reader) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, runs in (
        ("gamma", ["a_gamma_0.1", "a_gamma_0.5"]),
        ("prior_mass", ["a_prior_mass_0.5", "a_prior_mass_2"]),
        ("pair_weight_total", ["a_pair_weight_0.5", "a_pair_weight_2"]),
        ("evidence_weights", ["weights_x2"]),
    ):
        c: dict[str, Any] = {}
        for run in runs:
            g2, g1 = r.abl(run, "rocchio_mmr", G2), r.abl(run, "rocchio_mmr", G1)
            c[run] = {
                "g2": _short(g2),
                "g1": _short(g1),
                "qualifies": g2["ci_low"] > 0 and g1["ci_low"] > NON_INFERIORITY,
            }
        q = [k for k in c if c[k]["qualifies"]]
        out[name] = {
            "candidates": c,
            "adopted": _argbest(q, _key(c, "g2", "mean")),
        }
    return out


def _rule_p(r: _Reader) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in ("bayes_bt", "multifacet", "hybrid"):
        base_pc = r.cell("tune_base", s, G2)["predictive_calibration"]
        base_ece = base_pc["ece"] if base_pc else None
        c: dict[str, Any] = {}
        for run in ("prior_var_1", "prior_var_16"):
            g2 = r.abl(run, s, G2)
            pc = r.cell(run, s, G2)["predictive_calibration"]
            ece = pc["ece"] if pc else None
            ok = (
                g2["ci_low"] > NON_INFERIORITY
                and ece is not None
                and base_ece is not None
                and ece <= base_ece - 0.02
            )
            c[run] = {"g2": _short(g2), "ece": ece, "ece_base": base_ece, "qualifies": ok}
        q = [k for k in c if c[k]["qualifies"]]
        out[s] = {"candidates": c, "adopted": _argbest(q, _key(c, "ece"), low=True)}
    return out


def _g2_g1(r: _Reader, run: str, strat: str) -> dict[str, Any]:
    return {"g2": _short(r.abl(run, strat, G2)), "g1": _short(r.abl(run, strat, G1))}


def _rule_sw(r: _Reader) -> dict[str, Any]:
    pair = ("bayes_bt", "hybrid")
    siglip = {s: _g2_g1(r, "space_siglip2", s) for s in pair}
    adopted = all(
        siglip[s]["g2"]["ci_low"] > NON_INFERIORITY and siglip[s]["g1"]["ci_low"] > NON_INFERIORITY
        for s in pair
    )
    w: dict[str, Any] = {}
    for run in ("space_hybrid_w0.25", "space_hybrid_w0.75"):
        per: dict[str, Any] = {}
        for s in pair:
            g2 = r.abl(run, s, G2, ref="space_hybrid_w0.5")
            g1 = r.abl(run, s, G1, ref="space_hybrid_w0.5")
            per[s] = {
                "g2": _short(g2),
                "g1": _short(g1),
                "ok": g2["ci_low"] > 0 and g1["ci_low"] > NON_INFERIORITY,
            }
        w[run] = {
            "per": per,
            "qualifies": all(v["ok"] for v in per.values()),
            "avg_g2": sum(v["g2"]["mean"] for v in per.values()) / len(per),
        }
    qw = [k for k in w if w[k]["qualifies"]]
    return {
        "siglip2": siglip,
        "siglip2_adopted": adopted,
        "dinov2_reported": {s: _g2_g1(r, "space_dinov2", s) for s in LEARNERS},
        "w": w,
        "w_adopted": None if adopted else _argbest(qw, _key(w, "avg_g2")),
    }


def _rule_c(r: _Reader) -> dict[str, Any]:
    base = r.recovery("tune_base", "multifacet")
    c: dict[str, Any] = {}
    for run in (
        "facet_prune_off",
        "merge_q0.75",
        "merge_q0.99",
        "like_share_0.5",
        "birth_q0.85",
        "facet_penalty_1.75",
    ):
        g2 = r.abl(run, "multifacet", G2)
        rec = r.recovery(run, "multifacet")
        c[run] = {
            "g2": _short(g2),
            "recovery": rec,
            "recovery_base": base,
            "gain": rec - base,
            "qualifies": rec - base >= 0.05 and g2["ci_low"] > NON_INFERIORITY,
        }
    q = [k for k in c if c[k]["qualifies"]]
    return {"candidates": c, "adopted": _argbest(q, _key(c, "gain"))}


def _rule_h(r: _Reader) -> dict[str, Any]:
    base = r.recovery("tune_base", "hybrid")
    out: dict[str, Any] = {}
    for run in ("hybrid_blend_0", "hybrid_select_bayes"):
        g2 = r.abl(run, "hybrid", G2)
        rec = r.recovery(run, "hybrid")
        out[run] = {
            "g2": _short(g2),
            "recovery": rec,
            "recovery_base": base,
            "qualifies": g2["ci_low"] > 0 and rec >= base - 0.05,
        }
    return out


def _rule_r(r: _Reader) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in ("bayes_bt", "multifacet", "hybrid"):
        c: dict[str, Any] = {}
        for run in ("pca_32", "pca_128", "grid_unary", "weights_x2"):
            g2, g1 = r.abl(run, s, G2), r.abl(run, s, G1)
            c[run] = {
                "g2": _short(g2),
                "g1": _short(g1),
                "qualifies": g2["ci_low"] > 0 and g1["ci_low"] > NON_INFERIORITY,
            }
        out[s] = c
    return out


def apply_rules(report: Mapping[str, Any], analysis: Mapping[str, Any]) -> dict[str, Any]:
    """Every section-3 rule's candidates, deciding numbers and outcome (JSON-serialisable)."""
    r = _Reader(report, analysis)
    return {
        "budget": BUDGET,
        "rule_L": _rule_l(report),
        "rule_E": _rule_e(r),
        "rule_A": _rule_a(r),
        "rule_P": _rule_p(r),
        "rule_SW": _rule_sw(r),
        "rule_C": _rule_c(r),
        "rule_H": _rule_h(r),
        "rule_R": _rule_r(r),
        "tune_base_cells": {
            s: {f: r.cell("tune_base", s, f)["metrics"]["ndcg@24"]["mean"] for f in (G1, G2)}
            for s in LEARNERS
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m tastegraph_eval.phase5_rules REPORT ANALYSIS``: the rules as JSON on stdout."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m tastegraph_eval.phase5_rules REPORT ANALYSIS", file=sys.stderr)
        return 2
    with open(args[0]) as fr, open(args[1]) as fa:
        out = apply_rules(json.load(fr), json.load(fa))
    json.dump(out, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
