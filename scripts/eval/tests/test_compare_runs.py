"""Tests for scripts/eval/compare_runs.py (review DC-8): ``make test-ci-scripts``.

The committed ``docs/eval`` is compared with a copy of itself in which only volatile values were
changed (timings, latency milliseconds, provenance lines, latency.svg), which must print MATCH,
and with copies in which one real value changed, which must print DIFFERENCE.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "docs" / "eval"
_SRC = Path(__file__).resolve().parents[1] / "compare_runs.py"
_spec = importlib.util.spec_from_file_location("eval_compare_runs", _SRC)
assert _spec is not None
assert _spec.loader is not None
compare: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def _copy(tmp_path: Path) -> Path:
    out = tmp_path / "rerun"
    out.mkdir()
    for name in ("report.json", "RESULTS.md", *(p.name for p in EVAL.glob("*.svg"))):
        shutil.copy(EVAL / name, out / name)
    return out


def _volatile_rerun(tmp_path: Path) -> Path:
    """What a clean re-run looks like: same results, new timings / latency / provenance."""
    out = _copy(tmp_path)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    report["generated_at"] = "2027-01-01T00:00:00+00:00"
    report["git_sha"], report["git_dirty"] = "cf35913", False
    report["command"] = report["command"].replace(" --allow-dirty", "")
    report["timings"]["total_s"] = 1992.3
    report["latency"]["main"]["hybrid"]["recommend"]["p95_ms"] = 99.9
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    text = text.replace("simulate 2139.6 s, total 2574.5 s", "simulate 1710.5 s, total 1992.3 s")
    text = text.replace("| hybrid | 1.82 | 3.79 |", "| hybrid | 1.90 | 3.95 |")
    (out / "RESULTS.md").write_text(text, encoding="utf-8")
    (out / "latency.svg").write_text("<svg>new latency</svg>", encoding="utf-8")
    return out


def test_identical_runs_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert compare.main([str(EVAL), str(_copy(tmp_path))]) == 0
    assert capsys.readouterr().out.rstrip().endswith("RESULT: MATCH")


def test_volatile_only_differences_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert compare.main([str(EVAL), str(_volatile_rerun(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "volatile, ignored: latency.svg: bytes differ" in out
    assert out.rstrip().endswith("RESULT: MATCH")


@pytest.mark.parametrize("change", ["cells", "results_md", "chart", "latency_n", "task_count"])
def test_a_real_difference_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    out = _volatile_rerun(tmp_path)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    if change == "cells":
        report["cells"][0]["n_users"] = -1
    elif change == "latency_n":
        report["latency"]["main"]["hybrid"]["recommend"]["n"] += 1
    elif change == "task_count":
        report["timings"]["tasks"] += 1
    elif change == "results_md":
        md = (out / "RESULTS.md").read_text(encoding="utf-8")
        (out / "RESULTS.md").write_text(md.replace("**pass**", "**fail**", 1), encoding="utf-8")
    elif change == "chart":
        (out / "learning_curves.svg").write_text("<svg/>", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert compare.main([str(EVAL), str(out)]) == 1
    assert capsys.readouterr().out.rstrip().endswith("RESULT: DIFFERENCE")


def test_checkpoint_rows_compare_without_latency(tmp_path: Path) -> None:
    rows = [
        {"task_id": "a", "rows": [{"ndcg": 0.5, "latency_ms": {"recommend": 1.0}}]},
        {"task_id": "b", "rows": [{"ndcg": 0.7, "latency_ms": {"recommend": 2.0}}]},
    ]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "tasks.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    rows[0]["rows"][0]["latency_ms"] = {"recommend": 9.0}
    (b / "tasks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reversed(rows)), encoding="utf-8"
    )
    assert compare.compare_checkpoints(a, b) == ([], 2)
    rows[1]["rows"][0]["ndcg"] = 0.71
    (b / "tasks.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    problems, _ = compare.compare_checkpoints(a, b)
    assert problems == ["tasks.jsonl: 1 task row(s) differ, e.g. b"]
