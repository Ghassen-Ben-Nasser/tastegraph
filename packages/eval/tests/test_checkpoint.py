"""Resumable runs: the JSONL checkpoint, the load guard and the worker default."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tastegraph_eval import __main__ as cli
from tastegraph_eval.bundle import synthetic_bundle
from tastegraph_eval.checkpoint import Checkpoint, code_hash, run_key, task_id
from tastegraph_eval.config import Config, parse_config
from tastegraph_eval.runner import (
    MAX_DEFAULT_WORKERS,
    _Worker,
    default_workers,
    evaluate,
    execute,
    open_checkpoint,
    plan,
    wait_for_load,
)

STRATS = ["random", "rocchio_mmr"]


def _cfg(**over: Any) -> Config:
    data: dict[str, Any] = {
        "name": "ckpt",
        "bootstrap_resamples": 100,
        "heldout_pairs": 20,
        "facet_pool": 80,
        "workers": 1,
        "cka_sample": 100,
        "charts": False,
        "bundle": {"source": "synthetic", "synthetic_n": 300, "synthetic_seed": 2},
        "schedule": {"swipes": 3, "pairs": 3, "grids": 1, "feed": 1, "budgets": [4, 8]},
        "users": {
            "users_per_type": 2,
            "replicates": 2,
            "g1_min_support": 8,
            "g1_min_relevant": 8,
            "dense_kmeans_k": 6,
            "families": ["g2_heldout"],
            "types": {"g2_heldout": ["unimodal"]},
        },
        "runs": [{"name": "main", "strategies": STRATS}],
        "gates": [],
    }
    data.update(over)
    return parse_config(data)


def _strip(report: dict[str, Any]) -> str:
    drop = {"generated_at", "timings", "latency", "command"}
    return json.dumps({k: v for k, v in report.items() if k not in drop}, sort_keys=True)


def test_run_key_tracks_simulation_inputs_only() -> None:
    cfg = _cfg()
    manifest = synthetic_bundle(300, seed=2).manifest
    code = code_hash()
    base = run_key(cfg.to_dict(), manifest, code)
    # Execution / aggregation knobs do not change the key ...
    for over in ({"workers": 4}, {"max_load": 3.0}, {"bootstrap_resamples": 9}, {"charts": True}):
        assert run_key(_cfg(**over).to_dict(), manifest, code) == base
    # ... simulation inputs, the bundle and the code do.
    assert run_key(_cfg(heldout_pairs=21).to_dict(), manifest, code) != base
    assert run_key(cfg.to_dict(), {**manifest, "bundle_key": "other"}, code) != base
    assert run_key(cfg.to_dict(), manifest, "0" * 64) != base
    assert len(code) == 64
    assert task_id("main", "g2_heldout", "unimodal", 3, 1) == "main|g2_heldout|unimodal|3|1"


def test_checkpoint_append_load_and_torn_line(tmp_path: Path) -> None:
    ck = Checkpoint.open(tmp_path, "x", "k" * 64, {"note": 1})
    again = Checkpoint.open(tmp_path, "x", "k" * 64, {"note": 2})
    assert again.directory == ck.directory
    assert json.loads((ck.directory / "meta.json").read_text())["note"] == 1  # written once
    assert ck.load() == {}
    ck.repair()  # no file yet: no-op
    ck.append("a", [{"v": 1.5, "nan": float("nan")}])
    ck.append("b", [{"v": 2}])
    ck.append("a", [{"v": 3}])  # later line wins
    with ck.path.open("a") as fh:
        fh.write('{"run_key": "other", "task_id": "c", "rows": []}\n')  # another run: ignored
        fh.write("[1, 2]\n")  # not an object: ignored
        fh.write('{"run_key": "' + "k" * 64 + '", "task_id": "d", "ro')  # torn write
    done = ck.load()
    assert set(done) == {"a", "b"}
    assert done["a"] == [{"v": 3}]
    ck.repair()
    assert ck.path.read_bytes().endswith(b"[1, 2]\n")
    ck.append("e", [])
    assert set(ck.load()) == {"a", "b", "e"}


def test_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    cfg = _cfg()
    plain = evaluate(cfg, command="pytest", workers=1)
    root = tmp_path / "runs"
    bundle = synthetic_bundle(300, seed=2)
    tasks, _ = plan(cfg, bundle)
    ck = open_checkpoint(cfg, bundle, root)
    # Simulate a crash after two tasks: run them, then "die".
    execute(cfg, bundle, tasks[:2], workers=1, bundle_path=None, checkpoint=ck)
    assert len(ck.load()) == 2
    calls: list[str] = []
    orig = _Worker.__call__

    def counting(self: _Worker, task: Any) -> list[dict[str, Any]]:
        calls.append(task_id(task.run, task.family, task.user_type, task.index, task.replicate))
        return orig(self, task)

    mp = pytest.MonkeyPatch()
    mp.setattr(_Worker, "__call__", counting)
    try:
        resumed = evaluate(cfg, command="pytest", workers=1, checkpoint_root=root)
    finally:
        mp.undo()
    assert len(calls) == len(tasks) - 2  # finished tasks were skipped
    assert resumed["timings"]["checkpoint"] == str(ck.path)
    assert _strip(resumed) == _strip(plain)
    # A third invocation runs nothing and still reports the same numbers.
    calls.clear()
    mp.setattr(_Worker, "__call__", counting)
    try:
        third = evaluate(cfg, command="pytest", workers=1, checkpoint_root=root)
    finally:
        mp.undo()
    assert calls == []
    assert _strip(third) == _strip(plain)


def test_limit_marks_sample_preliminary() -> None:
    cfg = _cfg(preliminary=False)
    rep = evaluate(cfg, command="pytest", workers=1, limit=2)
    assert rep["timings"]["tasks"] == 2
    assert rep["timings"]["planned_tasks"] == 4
    assert rep["preliminary"] is True
    assert rep["label"].endswith("[sample]")
    full = evaluate(cfg, command="pytest", workers=1, limit=99)
    assert full["preliminary"] is False


def test_wait_for_load_pauses_until_below_cap() -> None:
    loads = iter([20.0, 18.0, 5.0])
    slept: list[float] = []
    logs: list[str] = []
    waited = wait_for_load(
        16.0,
        logs.append,
        poll_s=2.0,
        loadavg=lambda: (next(loads), 0.0, 0.0),
        sleep=slept.append,
    )
    assert waited == 4.0
    assert slept == [2.0, 2.0]
    assert "pausing" in logs[0]
    assert "resuming" in logs[-1]
    assert wait_for_load(None, logs.append) == 0.0
    assert wait_for_load(0.0, logs.append) == 0.0
    assert wait_for_load(1e9, logs.append, loadavg=lambda: (1.0, 0.0, 0.0)) == 0.0


def test_default_workers_capped() -> None:
    assert default_workers(_cfg(workers=0), cpu_count=12) == MAX_DEFAULT_WORKERS == 6
    assert default_workers(_cfg(workers=0), cpu_count=4) == 3
    assert default_workers(_cfg(workers=0), cpu_count=1) == 1
    assert default_workers(_cfg(workers=9), cpu_count=12) == 9
    assert _cfg().max_load == 16.0


def test_cli_checkpoint_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(
        'name = "cli"\nbootstrap_resamples = 50\nheldout_pairs = 10\nfacet_pool = 60\n'
        "cka_sample = 100\ncharts = false\n"
        '[bundle]\nsource = "synthetic"\nsynthetic_n = 250\n'
        "[schedule]\nswipes = 2\npairs = 2\ngrids = 1\nfeed = 1\nbudgets = [3, 6]\n"
        '[users]\nusers_per_type = 1\nreplicates = 2\nfamilies = ["g2_heldout"]\n'
        "dense_kmeans_k = 5\n"
        '[[runs]]\nname = "main"\nstrategies = ["random"]\n'
    )
    args = [
        "run",
        "--config",
        str(cfg_path),
        "--out",
        str(tmp_path / "out"),
        "--workers",
        "1",
        "--checkpoint-dir",
        str(tmp_path / "runs"),
        "--max-load",
        "0",
    ]
    assert cli.main(args) == 0
    printed = capsys.readouterr().out
    assert "checkpoint" in printed
    files = list((tmp_path / "runs").glob("cli-*/tasks.jsonl"))
    assert len(files) == 1
    n_lines = len(files[0].read_text().splitlines())
    assert n_lines == 4  # g2 unimodal + multimodal, 1 user, 2 replicates
    assert cli.main([*args, "--limit", "1", "--quiet"]) == 0
    assert len(files[0].read_text().splitlines()) == n_lines  # resumed: nothing re-run


def test_provenance_is_taken_at_the_start_of_the_run(tmp_path: Path) -> None:
    """Review P3-INT-01: an edit during the run does not rewrite the report's provenance."""
    import tastegraph_eval.runner as runner_mod  # noqa: PLC0415
    from tastegraph_eval.report import render_markdown  # noqa: PLC0415

    cfg = _cfg()
    hashes = iter(["a" * 64, "b" * 64, "b" * 64, "b" * 64])
    mp = pytest.MonkeyPatch()
    mp.setattr(runner_mod, "code_hash", lambda: next(hashes))
    try:
        rep = evaluate(cfg, command="pytest", workers=1, checkpoint_root=tmp_path / "runs")
    finally:
        mp.undo()
    bundle = synthetic_bundle(300, seed=2)
    start_key = run_key(cfg.to_dict(), bundle.manifest, "a" * 64)
    assert rep["code_hash"] == "a" * 64
    assert rep["run_key"] == start_key
    assert Path(rep["timings"]["checkpoint"]).parent.name == f"ckpt-{start_key[:12]}"
    assert rep["code_changed_during_run"] is True
    assert rep["code_hash_end"] == "b" * 64
    assert "code changed while this run was in flight" in render_markdown(rep)
    steady = evaluate(cfg, command="pytest", workers=1)
    assert steady["code_changed_during_run"] is False
    assert "code_hash_end" not in steady
    assert steady["code_hash"] == code_hash()
    assert "in flight" not in render_markdown(steady)
