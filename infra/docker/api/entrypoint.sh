#!/bin/sh
# Tastegraph API container entrypoint.
#
# With TASTEGRAPH_MIGRATE_ON_START=1 (the image default, used by docker compose) it runs
# `alembic upgrade head` before starting the server, retrying while the database comes up.
# Alembic takes a transaction-level lock on alembic_version, and upgrading an up-to-date
# schema is a no-op, so this is safe for the single-replica local stack. In production, set
# TASTEGRAPH_MIGRATE_ON_START=0 and run the same command once as a release step
# (docs/ARCHITECTURE.md §4) so that several replicas never race to migrate.
#
# Review SEC-P4-04: the server connects as a DML-only role (TASTEGRAPH_DATABASE_URL), which
# cannot run DDL. When TASTEGRAPH_MIGRATION_DATABASE_URL is set, the migration uses that URL
# (the schema owner) instead, through alembic's `-x db_url=` override; the server never sees it.
set -eu

if [ "${TASTEGRAPH_MIGRATE_ON_START:-0}" = "1" ]; then
    attempts="${TASTEGRAPH_MIGRATE_ATTEMPTS:-30}"
    i=1
    migrate() {
        if [ -n "${TASTEGRAPH_MIGRATION_DATABASE_URL:-}" ]; then
            alembic -c "${TASTEGRAPH_ALEMBIC_INI:-/app/services/api/alembic.ini}" \
                -x "db_url=${TASTEGRAPH_MIGRATION_DATABASE_URL}" upgrade head
        else
            alembic -c "${TASTEGRAPH_ALEMBIC_INI:-/app/services/api/alembic.ini}" upgrade head
        fi
    }
    until migrate; do
        if [ "$i" -ge "$attempts" ]; then
            echo "entrypoint: alembic upgrade head failed after $attempts attempts" >&2
            exit 1
        fi
        echo "entrypoint: database not ready, retrying migration ($i/$attempts)" >&2
        i=$((i + 1))
        sleep 2
    done
fi

# The owner credentials are only for the migration above: keep them out of the server's env.
unset TASTEGRAPH_MIGRATION_DATABASE_URL
exec "$@"
