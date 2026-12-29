import pytest

import tastegraph_eval
from tastegraph_eval.__main__ import main


def test_package_imports() -> None:
    assert tastegraph_eval.__version__ == "0.1.0"


def test_main_stub_returns_zero() -> None:
    assert main([]) == 0


def test_main_reads_sys_argv_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["tastegraph-eval", "--smoke"])
    assert main() == 0
