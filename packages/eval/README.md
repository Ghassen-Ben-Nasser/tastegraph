# tastegraph-eval

The simulation harness for Tastegraph strategies. It provides simulated designers with hidden
ground-truth taste (ADR-0007 families G1, G2 and G3), the product's session schedule run through
the frozen `Strategy` protocol, and metrics: NDCG and precision@10/24, mean utility, ILD,
coverage, pairwise accuracy, interactions-to-threshold, Hungarian facet recovery, ECE and
latency. Results carry bootstrap CIs and paired tests, and the report includes pre-registered
quality gates.

```bash
make eval-smoke   # synthetic bundle, < 1 min
make eval         # real bundle in data/derived/eval_bundle/
```

The documentation is in [`docs/eval/README.md`](../../docs/eval/README.md) and the report
format in [`docs/eval/SCHEMA.md`](../../docs/eval/SCHEMA.md). The bundle format lives in
`tastegraph_eval.bundle`.
