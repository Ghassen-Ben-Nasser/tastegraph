#!/usr/bin/env bash
# Samples API / Postgres container CPU + memory (docker stats), Postgres connections
# (pg_stat_activity on the app database) and the host 1-min load average every INTERVAL seconds
# into a CSV until killed. Used alongside k6 (docs/perf.md).
#   scripts/perf/sample.sh <compose project> <out.csv> [interval_s]
set -euo pipefail
PROJECT="${1:?compose project, e.g. tg-p3perf}"
OUT="${2:?output csv}"
INTERVAL="${3:-5}"
API="${PROJECT}-api-1"
PG="${PROJECT}-postgres-1"
echo "ts,api_cpu_pct,api_mem_mib,pg_cpu_pct,pg_mem_mib,pg_conn_total,pg_conn_active,pg_conn_idle,host_load1" > "$OUT"
to_mib() {  # "123.4MiB" / "1.2GiB" / "512KiB" -> MiB
  awk -v v="$1" 'BEGIN { n = v + 0; if (v ~ /GiB/) n *= 1024; else if (v ~ /KiB/) n /= 1024; printf "%.1f", n }'
}
while true; do
  ts="$(date +%s)"
  stats="$(docker stats --no-stream --format '{{.Name}} {{.CPUPerc}} {{.MemUsage}}' "$API" "$PG")"
  api_cpu="$(awk -v n="$API" '$1 == n { gsub("%", "", $2); print $2 }' <<<"$stats")"
  api_mem="$(to_mib "$(awk -v n="$API" '$1 == n { print $3 }' <<<"$stats")")"
  pg_cpu="$(awk -v n="$PG" '$1 == n { gsub("%", "", $2); print $2 }' <<<"$stats")"
  pg_mem="$(to_mib "$(awk -v n="$PG" '$1 == n { print $3 }' <<<"$stats")")"
  conns="$(docker exec "$PG" psql -U "${POSTGRES_USER:-tastegraph}" -d "${POSTGRES_DB:-tastegraph}" -tA -F, -c \
    "SELECT count(*), count(*) FILTER (WHERE state = 'active'), count(*) FILTER (WHERE state LIKE 'idle%')
     FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()")"
  load1="$(sysctl -n vm.loadavg 2>/dev/null | awk '{ print $2 }' || uptime | awk -F'load averages?: ' '{ print $2 }' | awk '{ print $1 }')"
  echo "$ts,$api_cpu,$api_mem,$pg_cpu,$pg_mem,$conns,$load1" >> "$OUT"
  sleep "$INTERVAL"
done
