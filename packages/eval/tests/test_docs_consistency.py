"""The written analysis quotes the served report, not an earlier run (review VER3-01).

The sixth full run changed hybrid's predictive calibration (RV3-03 filled its long lists), but
ANALYSIS.md kept the fifth run's values and four documents claimed every calibration cell was
unchanged. These checks tie the quoted numbers to ``docs/eval/report.json`` and forbid that
claim.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs"
ANALYSIS = DOCS / "eval" / "ANALYSIS.md"
REPORT = DOCS / "eval" / "report.json"

_CALIBRATION_LINE = re.compile(
    r"ECE: B (?P<ece_b>\d\.\d{3}), C (?P<ece_c>\d\.\d{3}), hybrid (?P<ece_h>\d\.\d{3})\. "
    r"Expected Brier: B (?P<bri_b>\d\.\d{3}), C (?P<bri_c>\d\.\d{3}), "
    r"hybrid (?P<bri_h>\d\.\d{3})\."
)


def _g2_predictive(report: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for cell in report["cells"]:
        if (
            cell["run"] == "main"
            and cell["family"] == "g2_heldout"
            and cell["user_type"] == "all"
            and cell.get("predictive_calibration")
        ):
            out[cell["strategy"]] = cell["predictive_calibration"]
    return out


def _quoted_calibration(text: str) -> dict[str, str]:
    section = text.split("**Calibration (predictive, G2).**", 1)
    assert len(section) == 2, "ANALYSIS.md lost its 'Calibration (predictive, G2)' bullet"
    match = _CALIBRATION_LINE.search(section[1][:400])
    assert match, "the G2 calibration line no longer has the 'ECE: B …, C …, hybrid …' form"
    return match.groupdict()


def test_analysis_quotes_the_served_reports_g2_predictive_calibration() -> None:
    if not REPORT.exists():  # pragma: no cover - the report is committed
        pytest.skip("docs/eval/report.json is absent")
    report = json.loads(REPORT.read_text())
    cells = _g2_predictive(report)
    quoted = _quoted_calibration(ANALYSIS.read_text())
    for key, strategy in (("b", "bayes_bt"), ("c", "multifacet"), ("h", "hybrid")):
        assert quoted[f"ece_{key}"] == f"{cells[strategy]['ece']:.3f}", strategy
        assert quoted[f"bri_{key}"] == f"{cells[strategy]['expected_brier']:.3f}", strategy


def test_the_fifth_run_calibration_is_rejected() -> None:
    """The check fails on the stale line it replaced (mutation guard)."""
    report = json.loads(REPORT.read_text())
    hybrid = _g2_predictive(report)["hybrid"]
    stale = (
        "**Calibration (predictive, G2).**\n  - ECE: B 0.153, C 0.150, hybrid 0.156. "
        "Expected Brier: B 0.248, C 0.232, hybrid 0.232.\n"
    )
    quoted = _quoted_calibration(stale)
    assert quoted["ece_h"] != f"{hybrid['ece']:.3f}"
    assert quoted["bri_h"] != f"{hybrid['expected_brier']:.3f}"


_SIXTH_RUN_DOCS = (
    DOCS / "eval" / "ANALYSIS.md",
    DOCS / "adr" / "ADR-0007-simulation-ground-truth.md",
    DOCS / "DECISIONS_LOG.md",
    DOCS / "review" / "phase3-findings.md",
)

# "every … calibration … identical to the fifth run" and "every other number identical to the
# fifth run": the sixth run changed hybrid's predictive calibration, so neither may be claimed.
_SAME_SENTENCE = r"(?:[^.]|\.json){0,120}?"
_FALSE_CLAIMS = (
    re.compile(rf"\bcalibration\b{_SAME_SENTENCE}\bidentical\s+to\s+the\s+fifth", re.IGNORECASE),
    re.compile(
        rf"\bevery\s+other\s+(?:number|metric\s+cell){_SAME_SENTENCE}\bidentical", re.IGNORECASE
    ),
)


@pytest.mark.parametrize("doc", _SIXTH_RUN_DOCS, ids=lambda p: p.name)
def test_no_document_claims_the_sixth_runs_calibration_is_unchanged(doc: Path) -> None:
    text = doc.read_text()
    for claim in _FALSE_CLAIMS:
        hit = claim.search(text)
        assert hit is None, f"{doc.name}: {hit.group(0)!r}"


@pytest.mark.parametrize(
    "stale",
    [
        "Every NDCG, precision, ILD,\n  coverage, calibration and facet-recovery number is "
        "identical to the fifth run's",
        "Every NDCG / precision / ILD / coverage / calibration cell and every `analysis.json` "
        "number is\n  identical to the fifth run's.",
        "9 of 9 gates; every\n  other number identical to the fifth run",
        "every other metric cell and `analysis.json` (apart from provenance) is\nidentical.",
    ],
)
def test_the_false_claim_patterns_catch_the_replaced_wording(stale: str) -> None:
    assert any(claim.search(stale) for claim in _FALSE_CLAIMS)
