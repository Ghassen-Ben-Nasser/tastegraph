#!/bin/sh
# tastegraph-migrate: wait for the database, `alembic upgrade head` as the schema owner, then
# narrow the API role's table grants.
#
# One command for every place that migrates (Phase 7):
#   - the compose entrypoint, when TASTEGRAPH_MIGRATE_ON_START=1 (local dev stack);
#   - the one-shot `migrate` job of infra/docker-compose.prod.yml;
#   - Fly's `release_command` (infra/deploy/fly.toml), once per release, before new machines start.
# It works with or without the image ENTRYPOINT in front of it: the entrypoint execs it untouched.
#
# Review SEC-P4-04: the server connects as a DML-only role (TASTEGRAPH_DATABASE_URL), which
# cannot run DDL. When TASTEGRAPH_MIGRATION_DATABASE_URL is set, the migration uses it (the schema
# owner); otherwise it falls back to TASTEGRAPH_DATABASE_URL.
#
# Review DS-P7-08: no URL is ever passed on a command line (alembic/env.py and the Python helpers
# read it from the environment), so the owner password is not visible in `ps` or
# /proc/<pid>/cmdline. Only "database not reachable yet" is retried (python -m
# tastegraph_api.db.wait: TASTEGRAPH_MIGRATE_ATTEMPTS tries, TASTEGRAPH_MIGRATE_RETRY_S apart);
# the migration itself runs once, so a real error (permission denied on CREATE EXTENSION, a bad
# password) fails the release at once.
#
# Review DS-P7-05: python -m tastegraph_api.db.grants then gives TASTEGRAPH_APP_DB_USER SELECT on
# the catalog and DML on the session tables only (a no-op if the role does not exist).
#
# Alembic takes a transaction-level lock on alembic_version and upgrading an up-to-date schema is
# a no-op, so a repeated run is safe.
set -eu

ini="${TASTEGRAPH_ALEMBIC_INI:-/app/services/api/alembic.ini}"

python -m tastegraph_api.db.wait
alembic -c "$ini" upgrade head
python -m tastegraph_api.db.grants
echo "tastegraph-migrate: schema at head"
