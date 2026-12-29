# Benchmarks (Day 1, ADR-0003 / ADR-0005 / ADR-0006)

Throwaway measurement scripts. They are not part of the product. Results are committed in `results/`.

| Script | ADR | Command |
|---|---|---|
| `vector_store_bench.py` | ADR-0003 | `docker run -d --rm --name tg-day1-bench -e POSTGRES_PASSWORD=tg -p 55433:5432 --shm-size=2g pgvector/pgvector:pg16 postgres -c shared_buffers=1GB -c maintenance_work_mem=2GB` then `uv run --no-project --with numpy --with 'psycopg[binary]' --with pgvector python -I scripts/bench/vector_store_bench.py --out scripts/bench/results/vector_store.json`, then `docker stop tg-day1-bench` |
| `per_request_bench.py` | ADR-0006 | `uv run --no-project --with numpy --with scipy python -I scripts/bench/per_request_bench.py --out scripts/bench/results/per_request_default.json` and the same command with `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ... --label 1thread --out scripts/bench/results/per_request_1thread.json` |
| `schema_checks.py` | ADR-0005 | `docker run -d --rm --name tg-fix-pg -e POSTGRES_USER=tastegraph -e POSTGRES_PASSWORD=tastegraph -e POSTGRES_DB=tastegraph -p 55434:5432 pgvector/pgvector:pg16`, `docker exec tg-fix-pg psql -U tastegraph -d tastegraph -c "CREATE EXTENSION IF NOT EXISTS vector;"`, `export TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:55434/tastegraph`, `uv run alembic -c services/api/alembic.ini upgrade head`, then `uv run python -I scripts/bench/schema_checks.py --out scripts/bench/results/schema_checks.json > scripts/bench/results/schema_checks.log` |
| `state_persistence_bench.py` | ADR-0005 | Same container and env as above, then `uv run python -I scripts/bench/state_persistence_bench.py --out scripts/bench/results/state_persistence.json > scripts/bench/results/state_persistence.log`, then `docker stop tg-fix-pg` |

All scripts use synthetic data only (no raw dataset access). Machine for the committed results: Apple M3 Pro, 36 GB, macOS 26.0.1, Python 3.12.5, numpy 2.6.0, Postgres 16.15 + pgvector 0.8.7 (Docker Desktop).
