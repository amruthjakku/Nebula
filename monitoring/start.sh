#!/bin/sh
set -eu

: "${PROM_SCRAPE_TARGET:=nebula-m4ga.onrender.com:443}"
export GF_SERVER_HTTP_PORT="${PORT:-3000}"
export GF_SERVER_ROOT_URL="${RENDER_EXTERNAL_URL:-http://localhost:${GF_SERVER_HTTP_PORT}}"
export GF_SERVER_ENFORCE_DOMAIN=false

mkdir -p /tmp/prometheus
sed "s|__SCRAPE_TARGET__|${PROM_SCRAPE_TARGET}|" \
  /etc/prometheus/prometheus.yml.tmpl > /tmp/prometheus.yml

/bin/prometheus \
  --config.file=/tmp/prometheus.yml \
  --storage.tsdb.path=/tmp/prometheus \
  --web.listen-address=127.0.0.1:9090 &

exec /run.sh
