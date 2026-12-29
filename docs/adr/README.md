# Architecture Decision Records

One ADR per significant decision. File name: `ADR-000N-kebab-title.md`. Each ADR has: Title,
Status (Accepted / Proposed), Date, Context, Options considered, Decision, Consequences,
Measurements (with the commands that produced them) or "TBD (Phase N)", References.

Decisions frozen at the Phase 0 gate change only through an amendment to the ADR (new dated
section, status note) — never a silent edit.

| ADR | Topic | Title |
|---|---|---|
| [ADR-0001](./ADR-0001-dataset.md) | Dataset | Dataset choice and license |
| [ADR-0002](./ADR-0002-embedding-models.md) | Embedding models | Embedding models (SigLIP 2 + DINOv2), versions, normalization, hybrid |
| [ADR-0003](./ADR-0003-vector-store.md) | Vector store | Vector store — pgvector as system of record, in-process exact numpy scoring on the hot path |
| [ADR-0004](./ADR-0004-posterior-method.md) | Posterior method | Posterior method for model B (Bayesian Bradley–Terry + logistic preference model) |
| [ADR-0005](./ADR-0005-state-persistence.md) | State persistence | Session, strategy-state and event persistence |
| [ADR-0006](./ADR-0006-realtime-vs-async.md) | Real-time vs async split | Real-time vs offline vs background split |
| [ADR-0007](./ADR-0007-simulation-ground-truth.md) | Simulation ground truth | Hidden-taste ground truth for simulated designers |
| [ADR-0008](./ADR-0008-image-storage.md) | Image storage | Image storage, thumbnail variants and delivery |
| [ADR-0009](./ADR-0009-deployment-target.md) | Deployment target | Deployment target |
