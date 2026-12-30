# ADR-0009: Deployment target

- **Status:**
  - **Accepted:** web on Vercel (user-approved direction).
  - **Proposed:** API host, managed Postgres and object storage. These need explicit user approval before any account is created or money is spent (brief §6).
- **Date:** 2026-12-29

## Context

Components to host (ADR-0003/0006/0008):

- **Web:** Next.js App Router. Vercel was decided by the user.
- **API:** FastAPI, a long-lived process holding an in-memory `CatalogView`.
  - Measured matrix sizes: 29.30 MB per model for 10k × 768 float32, up to 195.31 MB at 50k × 1024 (ADR-0003). Two models are expected to be resident, plus Python/numpy/scipy overhead.
  - Process RSS is **TBD (measured in Phase 2)**. Working assumption: 1 GB RAM is comfortable, 512 MB is tight.
  - Per-request math is about 10 ms p95 on an M3 Pro core (ADR-0006).
- **Postgres 16 + pgvector:**
  - Small data: embeddings for ≤ 10k items × 2 models plus HNSW indexes, about 40 MB table + 39 MB index per 10k × 768 model (ADR-0003 measurement), plus sessions/events.
  - Hot path: one state read, one optimistic write and one event insert per interaction.
- **Object storage + CDN** for ≤ 60k immutable thumbnail objects (ADR-0008). Total bytes are TBD (Phase 1).
- **Constraints:**
  - Portfolio demo with bursty, low traffic (a founder clicking through, plus our load test).
  - It must not cold-start badly when the evaluator first opens the link.
  - Small paid tiers are OK; the user approves before account creation.
  - GitHub repo `tastegraph` is private for now.

## Options considered

All prices below were read from the vendors' own pages on **2026-12-29**. "No date on page" means the page shows no last-updated date, so the price is as fetched today. Nothing here was verified by creating an account.

### API host

| Option | Relevant facts (source) | Fit |
|---|---|---|
| **Fly.io Machines** | shared-cpu-1x 256 MB $2.19/mo, 512 MB $3.69, **1 GB $6.70**, shared-cpu-2x 2 GB $13.39, performance-1x 2 GB $33.00 (iad/ewr pricing, billed per 30 days of runtime). Extra RAM $6/GB/mo. Stopped machines $0.15/GB rootfs. Volumes $0.15/GB/mo. Free plan: "$5 of usage per month once a card is added". ([docs.fly.io/about/pricing](https://docs.fly.io/about/pricing), no date on page.) Autostop: a cold start from stopped is "about 2 seconds or more for common apps", resume from suspended "a few hundred milliseconds" ([docs.fly.io/launch/autostop-autostart](https://docs.fly.io/launch/autostop-autostart), no date). | **Good.** Long-lived Docker container, `min_machines_running = 1` keeps the matrix warm, cheapest always-on 1 GB found. Same platform offers managed Postgres in the same region. |
| **Render web service** | free 512 MB $0, 0.5c-512mb **$7**, 1c-2g **$25**, 2c-4g $85 ([render.com/pricing](https://render.com/pricing), no date). Free services spin down after 15 min idle, and spin-up takes "about one minute" ([render.com/docs/free](https://render.com/docs/free), no date). | OK on paid (simple Docker deploys). Free is unsuitable: a one-minute cold start for the evaluator. 512 MB is tight, so realistically $25 for 2 GB. |
| **Railway** | Hobby $5/mo including $5 usage. Pro $20 including $20. CPU ≈ $20 per vCPU-month, RAM ≈ $10 per GB-month, volumes ≈ $0.15/GB, egress $0.05/GB. Hobby and above are always-on ([railway.com/pricing](https://railway.com/pricing), no date; sample measurements dated December 2026). | OK. Usage-based, so cost depends on actual CPU. 1 GB RAM always-on is about $10/mo in memory alone, plus CPU (estimate from the listed rates, not a quote). |
| **Google Cloud Run** | Request-based: $0.000024/vCPU-s active, $0.0000025/GiB-s active, idle min-instance $0.0000025/vCPU-s and $0.0000025/GiB-s (as rendered by the fetch; verify on the page before deciding), $0.40/M requests. Free tier 180k vCPU-s, 360k GiB-s, 2M requests per month ([cloud.google.com/run/pricing](https://cloud.google.com/run/pricing), no date). | Workable only with `min-instances = 1` (otherwise every scale-from-zero reloads the matrix). Needs a GCP project + billing account and a separate DB. More setup than Fly for no gain here. |
| **Vercel Python Functions (Fluid compute)** | Python 3.12–3.15, FastAPI preset, 500 MB bundle (5 GB "large functions" beta), memory Hobby 2 GB / 1 vCPU, Pro up to 4 GB / 2 vCPU, max duration 300 s Hobby ([vercel.com/docs/functions/runtimes/python](https://vercel.com/docs/functions/runtimes/python) lastUpdated 2026-12-15; [limits](https://vercel.com/docs/functions/limitations) lastUpdated 2026-12-11). Hobby includes 4 h Active CPU and 360 GB-h provisioned memory per month ([vercel.com/docs/plans/hobby](https://vercel.com/docs/plans/hobby), lastUpdated 2026-11-12). | **Poor fit unless proven otherwise.** Instances are not guaranteed to stay warm. Each new instance must reload the catalog (tens to hundreds of MB from Postgres, or bundle `.npy` files into the 500 MB bundle) before answering, which would blow the 120 ms budget on cold paths. Instance-level in-memory state across requests is not a documented guarantee. Kept as a possible Phase 7 experiment (measure cold-start p95), not the plan. |

### Managed Postgres with pgvector

| Option | Relevant facts (source) | Fit |
|---|---|---|
| **Fly Managed Postgres (MPG)** | Developer: shared-1x, 256 MB, **$4/mo, storage included** (1 GB start, 5 GB cap). Basic: shared-2x, 1 GB, $38/mo + $0.28/GB. Starter: 2 GB, $72. **pgvector supported** ([docs.fly.io/mpg](https://docs.fly.io/mpg), no date). | **Good for the demo.** Same region as the API (private network, low RTT). Developer is small but our DB load is tiny. HNSW index builds on 256 MB need a reduced `maintenance_work_mem` and run offline. |
| **Neon (via Vercel Marketplace or direct)** | Free: 100 CU-hours/project, 1 GB storage/project, suspends after 5 min idle (cannot be turned off), resume "typically within a few hundred milliseconds". Launch: $0.106/CU-hour + $0.35/GB-month, suspension can be disabled ([neon.com/pricing](https://neon.com/pricing), **last updated 2026-12-23**). pgvector with HNSW supported ([neon.com/docs/extensions/pgvector](https://neon.com/docs/extensions/pgvector), last updated 2026-12-09). Marketplace: "Billing is managed through Vercel", "Plans starting at $0" ([vercel.com/marketplace/neon](https://vercel.com/marketplace/neon), no date). | **Good alternative**, especially at $0. Risks: the first request after 5 min idle pays a resume, so the evaluator's first click is slower, by an amount TBD and measured if chosen. The API host would sit in a different provider/network from the DB, so the RTT is TBD. |
| **Supabase** | Free: 500 MB DB, "paused after 1 week of inactivity". Pro from $25/mo incl. $10 compute credit (covers Micro 1 GB), 8 GB disk, $0.125/GB over ([supabase.com/pricing](https://supabase.com/pricing), no date). pgvector support on Supabase was not verified today (commonly documented by the vendor; check before choosing). | Free tier pausing after a week of inactivity is risky for a portfolio link that may sit idle. Pro at $25 is more than needed. |
| **Render Postgres** | free 256 MB (expires 30 days after creation, [render.com/docs/free](https://render.com/docs/free)), 0.1c-256mb $6, 0.5c-1g $19, 1c-2g $40; storage $0.30/GB ([render.com/pricing](https://render.com/pricing), no date). pgvector supported via `CREATE EXTENSION vector`, version not stated ([render.com/docs/postgresql-extensions](https://render.com/docs/postgresql-extensions), no date). | Fine if the API is on Render. The free DB expiring after 30 days rules out the free tier. |

### Object storage / CDN

| Option | Relevant facts (source) | Fit |
|---|---|---|
| **Cloudflare R2** | Standard $0.015/GB-month, rising to **$0.0185** for new pay-as-you-go subscriptions from 2027-01-01. Class A $4.50/M, Class B $0.36/M, **egress free**. Free tier 10 GB-month, 1M Class A, 10M Class B per month ([developers.cloudflare.com/r2/pricing](https://developers.cloudflare.com/r2/pricing/), dateModified 2026-12-15). | **Best fit.** S3 API (drop-in for the MinIO `S3Store`, ADR-0008). Immutable thumbnails served via an R2 public bucket / custom domain on Cloudflare's CDN. The expected footprint is very likely inside the free tier, but the total bytes are TBD (Phase 1). |
| **Vercel Blob** | Hobby includes 1 GB storage, 10k simple ops, 2k advanced ops, 10 GB data transfer. Exceeding a Hobby limit means losing Blob access for 30 days. Pro is usage-based (example rates on the page: $0.023/GB storage, $5/M advanced ops, $0.05/GB transfer in iad1) ([vercel.com/docs/vercel-blob/usage-and-pricing](https://vercel.com/docs/vercel-blob/usage-and-pricing), lastUpdated 2026-12-16). | Not S3-compatible (SDK-specific), so it breaks the single `S3Store` abstraction. The 2k advanced-ops Hobby cap is below our ≤ 60k uploads. **Rejected.** |
| **AWS S3 + CloudFront** | Not price-checked today (not needed for the recommendation). | Works with the same `S3Store`. More IAM/CDN setup than R2, and S3 egress is not free. Kept as the generic production option in docs. |

### Web (decided): Vercel

- Hobby $0, Pro $20/mo ([vercel.com/pricing](https://vercel.com/pricing), no date).
- Vercel's Terms state that under a Hobby plan you "shall only use the Services … for your personal or non-commercial use" ([vercel.com/terms](https://vercel.com/terms); found via search on 2026-12-29, page not opened directly).
- A personal portfolio demo is plausibly personal, non-commercial use, but because it accompanies a paid freelance application, **the user should decide Hobby or Pro**. This is flagged, not assumed.
- With the custom image loader (ADR-0008), Vercel Image Optimization usage is zero.

## Decision (Proposed: needs user approval before any account is created)

> **User decision 2026-12-29:** web goes on **Vercel Hobby** (personal plan), chosen by the user after the non-commercial-terms caveat below was raised. API/DB/storage accounts remain Proposed until the user approves their creation (Phase 7).

**Recommended combination:**

| Component | Choice | Plan | Monthly cost (from the prices above) |
|---|---|---|---|
| Web | Vercel | Hobby (or Pro if the user judges this commercial use) | $0 (or $20) |
| API | Fly.io Machine, Docker image from `infra/`, 1 always-on machine (`min_machines_running = 1`, `auto_stop_machines = "off"`), region near the DB, **same region as Vercel functions' default `iad1`** → Fly `iad` | shared-cpu-1x, 1 GB | $6.70 |
| Postgres + pgvector | Fly Managed Postgres, same region `iad` | Developer (256 MB, storage included up to 5 GB) | $4.00 |
| Thumbnails | Cloudflare R2 public bucket + custom domain/CDN | Free tier (≤ 10 GB-month) | $0 expected (TBD: confirmed once Phase 1 measures the thumbnail bytes) |
| **Total** | | | **≈ $10.70/mo** with Vercel Hobby, **≈ $30.70/mo** with Vercel Pro |

Possible offsets, not counted: Fly's "$5 of usage per month once a card is added" free-plan allowance. Taxes are excluded. These are list-price estimates, not quotes.

**Fallbacks:**

- If the API needs > 1 GB RSS (TBD Phase 2): Fly shared-cpu-2x 2 GB at $13.39, total ≈ $17.39 with Hobby.
- If Fly MPG Developer (256 MB) proves too small under the load test (Phase 3): Neon Launch (usage-based, disable suspension) or Fly MPG Basic ($38).
- **$0 variant** (if the user wants zero spend): Vercel Hobby + Neon Free + R2 free + Fly with autostop (suspend).
  - Trades away warm-start latency: Fly resume is a few hundred ms per the docs, and the matrix stays in memory only if *suspend* (not stop) is used.
  - Neon resumes after 5 min idle.
  - Expect a slower first request. Measure before choosing it.

**Rejected:**

- Vercel Python functions for the API (in-memory catalog + cold starts; see table).
- Render free (one-minute spin-up, DB expires after 30 days).
- Supabase free (pauses after a week idle).
- Vercel Blob (not S3-compatible, Hobby op caps).
- Cloud Run (more setup, no advantage at this scale).

## Consequences

- `infra/` must contain:
  - a production multi-stage Dockerfile for the API (non-root, healthcheck)
  - `fly.toml` (`min_machines_running = 1`, http checks on `/v1/ready`)
  - a Vercel project config for `apps/web` (env `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_MEDIA_URL`)
  - R2 env (`TASTEGRAPH_S3_ENDPOINT_URL`, `TASTEGRAPH_S3_BUCKET`, `TASTEGRAPH_S3_ACCESS_KEY_ID`, `TASTEGRAPH_S3_SECRET_ACCESS_KEY`), plus `TASTEGRAPH_DATABASE_URL` for the API
  - templates only, not executed (brief Phase 7)
  - *Phase 6 note (2026-12-30):* these now exist in `infra/deploy/` (`fly.toml`, `vercel.json`, `env.production.example`). The endpoint and variable names above were corrected to the real ones (`/v1/ready`, `NEXT_PUBLIC_MEDIA_URL`; the draft said `/readyz` and `NEXT_PUBLIC_MEDIA_BASE_URL`).
- Strict CORS on the API: allow only the Vercel production domain (+ preview pattern if desired).
- Cross-provider hops: browser → Vercel (web) → browser → Fly (API) directly; the API is not proxied through Vercel functions, to avoid double cold starts. Fly ↔ Fly MPG is on the private network.
- The pipeline (`make seed`) runs locally and pushes to the prod DB/bucket with prod credentials. It is a one-off and must be documented in RUNBOOK.
- Latency on the real host is **TBD (Phase 7)**: re-run `scripts/bench/per_request_bench.py` on the Fly machine and the k6/Locust test against the deployed API.

## Measurements

No deployment measurements yet. **TBD (Phase 7)**, after user approval of the accounts. The local inputs to this decision (matrix sizes, per-request compute) are in ADR-0003 and ADR-0006.

## References (all fetched 2026-12-29)

- Fly.io pricing: https://docs.fly.io/about/pricing ; Fly MPG: https://docs.fly.io/mpg ; Fly autostop/autostart: https://docs.fly.io/launch/autostop-autostart
- Render pricing: https://render.com/pricing ; Render free tier: https://render.com/docs/free ; Render Postgres extensions: https://render.com/docs/postgresql-extensions
- Railway pricing: https://railway.com/pricing
- Google Cloud Run pricing: https://cloud.google.com/run/pricing
- Vercel pricing: https://vercel.com/pricing ; Hobby plan (2026-11-12): https://vercel.com/docs/plans/hobby ; Fair use (2026-12-15): https://vercel.com/docs/limits/fair-use-guidelines ; Python runtime (2026-12-15): https://vercel.com/docs/functions/runtimes/python ; Function limits (2026-12-11): https://vercel.com/docs/functions/limitations ; Blob pricing (2026-12-16): https://vercel.com/docs/vercel-blob/usage-and-pricing ; Neon on Marketplace: https://vercel.com/marketplace/neon ; Terms: https://vercel.com/terms
- Neon pricing (2026-12-23): https://neon.com/pricing ; Neon pgvector (2026-12-09): https://neon.com/docs/extensions/pgvector
- Supabase pricing: https://supabase.com/pricing
- Cloudflare R2 pricing (2026-12-15): https://developers.cloudflare.com/r2/pricing/
