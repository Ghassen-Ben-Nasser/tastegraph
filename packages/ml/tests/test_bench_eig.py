"""The committed EIG accuracy benchmark (ADR-0004 table; MLR-03) runs and is sane."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_eig.py"


def test_bench_eig_small_grid(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("bench_eig", _PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = mod.run([8, 32], m_max=3.0, sd_max=2.0, grid=5, draws=40_000, rows=8, repeats=2)
    assert [r["nodes"] for r in recs] == [8, 32]
    assert recs[1]["max_error_bits"] < 5e-3
    assert recs[0]["pairs"] == 28
    assert mod.main(["--grid", "3", "--mc", "2000", "--rows", "4", "--repeats", "1"]) == 0
    assert "| nodes |" in capsys.readouterr().out
