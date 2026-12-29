-- Runs once on first container start (docker-entrypoint-initdb.d).
-- The schema is owned by Alembic migrations in services/api; this file only enables pgvector.
CREATE EXTENSION IF NOT EXISTS vector;
