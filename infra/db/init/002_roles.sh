#!/usr/bin/env bash
# Least-privilege role for the API (review SEC-P4-04).
#
# Runs once on first container start (docker-entrypoint-initdb.d, after 001_extensions.sql),
# and is idempotent, so `make db-roles` can apply it to an existing volume:
#   docker compose -f infra/docker-compose.yml exec -T postgres bash < infra/db/init/002_roles.sh
#
# POSTGRES_USER (the owner, a superuser created by the image) owns the schema: Alembic migrations
# and the pipeline's load stage run as it. The API connects as TASTEGRAPH_APP_DB_USER, which is
# NOSUPERUSER / NOCREATEDB / NOCREATEROLE and gets CONNECT, schema USAGE, DML on every table and
# USAGE / SELECT on every sequence, including the ones future migrations create (ALTER DEFAULT
# PRIVILEGES for the owner role). It cannot run DDL, COPY ... PROGRAM or create roles.
set -euo pipefail

APP_USER="${TASTEGRAPH_APP_DB_USER:-tastegraph_app}"
APP_PASSWORD="${TASTEGRAPH_APP_DB_PASSWORD:-tastegraph-app}"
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
SELECT format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO %I',
              :'app_user') \gexec
SELECT format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO %I', :'app_user') \gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public '
              'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO %I', :'owner', :'app_user') \gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public '
              'GRANT USAGE, SELECT ON SEQUENCES TO %I', :'owner', :'app_user') \gexec
SQL
echo "002_roles: role $APP_USER ready (DML only on $DB.public)"
