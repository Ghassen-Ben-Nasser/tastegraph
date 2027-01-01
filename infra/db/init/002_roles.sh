#!/usr/bin/env bash
# Least-privilege role for the API (reviews SEC-P4-04, DS-P7-04, DS-P7-05).
#
# Runs once on first container start (docker-entrypoint-initdb.d, after 001_extensions.sql),
# and is idempotent, so `make db-roles` can apply it to an existing volume:
#   docker compose -f infra/docker-compose.yml exec -T postgres bash < infra/db/init/002_roles.sh
# and docs/DEPLOY.md §5 runs it against the managed database from a workstation.
#
# TASTEGRAPH_APP_DB_PASSWORD is REQUIRED: there is no fallback password (review DS-P7-04). The
# compose files pass it explicitly (the dev stack its dev value, the prod stack a random one).
#
# POSTGRES_USER (the owner) owns the schema: Alembic migrations and the pipeline's load stage run
# as it. The API connects as TASTEGRAPH_APP_DB_USER, which is NOSUPERUSER / NOCREATEDB /
# NOCREATEROLE and gets CONNECT and schema USAGE here. Its table privileges are narrow (review
# DS-P7-05): SELECT on the catalog tables and alembic_version, DML on the session tables only
# (events: SELECT and INSERT). They are granted by `tastegraph-migrate` after every migration
# (python -m tastegraph_api.db.grants: the tables exist only from then on), and also here when
# the tables already exist. Older versions of this script granted DML on every table and set
# default privileges for future tables; both are revoked below.
set -euo pipefail

APP_USER="${TASTEGRAPH_APP_DB_USER:-tastegraph_app}"
APP_PASSWORD="${TASTEGRAPH_APP_DB_PASSWORD:?set TASTEGRAPH_APP_DB_PASSWORD (openssl rand -hex 24); there is no default}"
OWNER="${POSTGRES_USER:-tastegraph}"
DB="${POSTGRES_DB:-$OWNER}"

psql -v ON_ERROR_STOP=1 --username "$OWNER" --dbname "$DB" \
  -v app_user="$APP_USER" -v app_password="$APP_PASSWORD" -v owner="$OWNER" -v db="$DB" <<'SQL'
SELECT format('CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD %L',
              :'app_user', :'app_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_user') \gexec
SELECT format('ALTER ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD %L',
              :'app_user', :'app_password') \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'db', :'app_user') \gexec
SELECT format('REVOKE CREATE ON SCHEMA public FROM PUBLIC') \gexec
SELECT format('GRANT USAGE ON SCHEMA public TO %I', :'app_user') \gexec
-- Undo the broad defaults of older versions: new tables get no privileges until grants.py
-- lists them (a test fails when a model table is missing from it).
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public '
              'REVOKE ALL ON TABLES FROM %I', :'owner', :'app_user') \gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public '
              'GRANT USAGE, SELECT ON SEQUENCES TO %I', :'owner', :'app_user') \gexec
-- Same grants as tastegraph_api.db.grants, for the tables that exist already (an existing
-- volume, a restored dump). Keep the two lists equal (services/api/tests/test_deploy_fixes.py).
SELECT format('REVOKE ALL ON ALL TABLES IN SCHEMA public FROM %I', :'app_user') \gexec
SELECT format('GRANT SELECT ON TABLE %I TO %I', t, :'app_user')
FROM unnest(ARRAY['items', 'item_images', 'embeddings', 'projections', 'projection_points',
                  'alembic_version']) AS t
WHERE to_regclass(format('public.%I', t)) IS NOT NULL \gexec
SELECT format('GRANT %s ON TABLE %I TO %I', p, t, :'app_user')
FROM (VALUES ('sessions', 'SELECT, INSERT, UPDATE, DELETE'),
             ('strategy_states', 'SELECT, INSERT, UPDATE'),
             ('events', 'SELECT, INSERT'),
             ('journey_events', 'SELECT, INSERT')) AS g(t, p)
WHERE to_regclass(format('public.%I', t)) IS NOT NULL \gexec
SELECT format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO %I', :'app_user') \gexec
SQL
echo "002_roles: role $APP_USER ready (SELECT on the catalog, DML on the session tables of $DB.public)"
