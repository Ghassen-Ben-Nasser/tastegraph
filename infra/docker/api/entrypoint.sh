#!/bin/sh
# Tastegraph API container entrypoint.
#
# With TASTEGRAPH_MIGRATE_ON_START=1 (the image default, used by the local docker compose stack)
# it runs `tastegraph-migrate` (alembic upgrade head as the schema owner, with retries) before
# starting the server. That is safe for the single-replica local stack. In production
# (infra/docker-compose.prod.yml, infra/deploy/fly.toml) TASTEGRAPH_MIGRATE_ON_START=0 and the
# same command runs once as a separate job / release step, so replicas never race to migrate.
#
# `tastegraph-migrate` given as the command is exec'd as is, with the owner URL still in its
# environment (Phase 7: a release step run through this entrypoint must still see it).
set -eu

case "${1:-}" in
    tastegraph-migrate) exec "$@" ;;
esac

if [ "${TASTEGRAPH_MIGRATE_ON_START:-0}" = "1" ]; then
    tastegraph-migrate
fi

# The owner credentials are only for the migration above: keep them out of the server's env.
unset TASTEGRAPH_MIGRATION_DATABASE_URL
exec "$@"
