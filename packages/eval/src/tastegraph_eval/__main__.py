"""``tastegraph-eval`` command line.

Usage::

    tastegraph-eval run --config packages/eval/configs/full.toml --out docs/eval/ \
        --checkpoint-dir data/derived/eval_runs
    tastegraph-eval run --config packages/eval/configs/smoke.toml --out <dir>
    tastegraph-eval write-synthetic-bundle --out data/derived/eval_bundle
    tastegraph-eval analyze --checkpoint data/derived/eval_runs/full-<key> \
        --out docs/eval/analysis.json
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections.abc import Sequence

# Pin BLAS before numpy is imported anywhere in this process: parallelism is across users.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tastegraph-eval", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run an evaluation config and write the report")
    run.add_argument("--config", required=True, help="TOML config path")
    run.add_argument("--out", required=True, help="output directory (report.json, RESULTS.md)")
    run.add_argument("--workers", type=int, default=None, help="processes (default: config)")
    run.add_argument("--bundle", default=None, help="override bundle directory or root")
    run.add_argument(
        "--checkpoint-dir",
        default=None,
        help="make the run resumable: append finished tasks to <dir>/<config>-<key>/tasks.jsonl",
    )
    run.add_argument(
        "--max-load",
        type=float,
        default=None,
        help="pause task submission while the 1-min load average exceeds this (default: config)",
    )
    run.add_argument(
        "--limit", type=int, default=None, help="run an evenly spaced sample of N tasks only"
    )
    run.add_argument("--quiet", action="store_true")
    run.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run a non-preliminary config although the git working tree has uncommitted "
        "changes (the report then says so); refused by default (review P4-ML-09)",
    )
    run.add_argument(
        "--strict-gates", action="store_true", help="exit 1 when any quality gate fails"
    )
    ana = sub.add_parser("analyze", help="checkpoint-level analysis (docs/eval/analysis.json)")
    ana.add_argument("--checkpoint", required=True, help="run checkpoint dir or its tasks.jsonl")
    ana.add_argument("--out", required=True, help="output JSON path")
    syn = sub.add_parser("write-synthetic-bundle", help="write the synthetic bundle to disk")
    syn.add_argument("--out", required=True)
    syn.add_argument("-n", type=int, default=300)
    syn.add_argument("--seed", type=int, default=0)
    return p


def refuse_dirty(*, preliminary: bool, dirty: bool | None, allow: bool) -> bool:
    """True when a result run must not start: non-preliminary, uncommitted changes, no opt-in.

    Review P4-ML-09: the Phase 3 tuning report that set the exploration default came from a
    dirty tree, so its numbers could not be reproduced from any commit.
    """
    return not preliminary and bool(dirty) and not allow


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Exit code 1 when a strategy session raised (always) or, with
    ``--strict-gates``, when a gate failed. Gate failures are otherwise reported, not fatal:
    ``make eval`` must regenerate an honest report either way."""
    args = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "write-synthetic-bundle":
        from tastegraph_eval.bundle import synthetic_bundle, write_bundle  # noqa: PLC0415

        path = write_bundle(synthetic_bundle(args.n, seed=args.seed), args.out)
        print(f"wrote {path}")
        return 0

    if args.cmd == "analyze":
        from tastegraph_eval.analysis import analyze, load_rows, write_analysis  # noqa: PLC0415

        rows = load_rows(args.checkpoint)
        out = write_analysis(analyze(rows, str(args.checkpoint)), args.out)
        print(f"wrote {out} ({len(rows)} sessions)")
        return 0

    from dataclasses import replace  # noqa: PLC0415

    from tastegraph_eval.config import load_config  # noqa: PLC0415
    from tastegraph_eval.report import write_report  # noqa: PLC0415
    from tastegraph_eval.runner import evaluate, git_dirty  # noqa: PLC0415

    cfg = load_config(args.config)
    if refuse_dirty(
        preliminary=cfg.preliminary or args.limit is not None,
        dirty=git_dirty(),
        allow=args.allow_dirty,
    ):
        print(
            "refusing to run a non-preliminary config on a dirty working tree: commit first "
            "(the report must name the code it ran) or pass --allow-dirty (review P4-ML-09)",
            file=sys.stderr,
        )
        return 2
    if args.bundle:
        cfg = replace(cfg, bundle=replace(cfg.bundle, source="path", path=args.bundle))
    command = "tastegraph-eval " + " ".join(
        shlex.quote(a) for a in (sys.argv[1:] if argv is None else argv)
    )
    report = evaluate(
        cfg,
        command=command,
        workers=args.workers,
        progress=not args.quiet,
        checkpoint_root=args.checkpoint_dir,
        max_load=args.max_load,
        limit=args.limit,
    )
    paths = write_report(report, args.out)
    if not args.quiet:
        for p in paths:
            print(f"wrote {p}")
        for g in report["gates"]:
            print(f"gate [{g['status']:>7}] {g['name']}")
        print(
            f"sessions={report['timings']['sessions']} errors={report['n_errors']} "
            f"total={report['timings']['total_s']:.1f}s"
        )
    failed = any(g["status"] == "fail" for g in report["gates"])
    return 1 if report["n_errors"] or (failed and args.strict_gates) else 0


if __name__ == "__main__":
    raise SystemExit(main())
