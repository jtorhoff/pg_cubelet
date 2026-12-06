#!/usr/bin/env bash
# Smoke-tests a pg_pinecone Docker image: starts it with pg_pinecone preloaded, then
# creates the extensions and runs the local engines end to end (no network, no API key).
# CI builds the Dockerfile and runs this against the image (.github/workflows/ci.yml). Usage:
#   ./scripts/docker-smoke.sh <image> <pg-major>
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <image> <pg-major>" >&2
    exit 2
fi
IMAGE="$1"
PG_MAJOR="$2"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
crate_version="$(grep -m1 '^version = ' "$REPO_ROOT/pg_pinecone/Cargo.toml" | sed -E 's/version = "(.*)"/\1/')"
echo "== docker smoke: $IMAGE (pg_pinecone $crate_version on Postgres $PG_MAJOR) ==" >&2

cid=""
cleanup() {
    local status=$?
    set +e
    if [ -n "$cid" ]; then
        if [ "$status" -ne 0 ]; then
            echo "---- container log (tail) ----" >&2
            docker logs --tail 60 "$cid" >&2
        fi
        docker rm -f "$cid" >/dev/null
    fi
    exit "$status"
}
trap cleanup EXIT

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

cid="$(docker run -d -e POSTGRES_PASSWORD=smoke "$IMAGE" -c shared_preload_libraries=pg_pinecone -c fsync=off)"

# The entrypoint's init server listens on the socket only, so a TCP answer is the real server.
ready=0
for _ in $(seq 1 60); do
    [ "$(docker inspect -f '{{.State.Running}}' "$cid")" = true ] || fail "the container exited during startup"
    if docker exec "$cid" pg_isready -q -h 127.0.0.1 -U postgres; then
        ready=1
        break
    fi
    sleep 1
done
[ "$ready" -eq 1 ] || fail "Postgres did not accept connections within 60s"

psql_pg() {
    docker exec -e PGPASSWORD=smoke -e PGOPTIONS="${PGOPTIONS:-}" "$cid" \
        psql -X -q -h 127.0.0.1 -U postgres -d postgres -v ON_ERROR_STOP=1 "$@"
}
scalar() { psql_pg -tAc "$1"; }

server_major="$(scalar "SELECT current_setting('server_version_num')::int / 10000")"
[ "$server_major" = "$PG_MAJOR" ] || fail "server is Postgres $server_major, expected $PG_MAJOR"
[ "$(scalar 'SHOW shared_preload_libraries')" = "pg_pinecone" ] || fail "pg_pinecone is not preloaded"
launcher=0
for _ in $(seq 1 30); do
    launcher="$(scalar "SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'pg_pinecone launcher'")"
    [ "$launcher" -ge 1 ] && break
    sleep 1
done
[ "$launcher" -ge 1 ] || fail "the pg_pinecone launcher background worker did not start"
echo "PASS: Postgres $PG_MAJOR started with pg_pinecone preloaded (launcher running)" >&2

psql_pg -c "CREATE EXTENSION vector"
psql_pg -c "CREATE EXTENSION pg_pinecone"
installed="$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'")"
[ "$installed" = "$crate_version" ] || fail "CREATE EXTENSION installed '$installed', expected '$crate_version'"
echo "PASS: CREATE EXTENSION pg_pinecone installed at $installed" >&2

for obj in tables outbox secret; do
    [ "$(scalar "SELECT to_regclass('pinecone.$obj') IS NOT NULL")" = "t" ] \
        || fail "pinecone.$obj missing after a fresh install"
done
psql_pg -c "SELECT * FROM pinecone.status()" >/dev/null
echo "PASS: core schema objects present (tables/outbox/secret/status())" >&2

psql_pg -c "CREATE TABLE smoke_docs (id bigint PRIMARY KEY, embedding vector(3))"
psql_pg -c "INSERT INTO smoke_docs (id, embedding) VALUES (1, '[1,0,0]'), (2, '[0,1,0]')"
psql_pg -c "SELECT pinecone.track('smoke_docs')" >/dev/null
top_id="$(scalar "SELECT id FROM pinecone.topk('smoke_docs', ARRAY[1,0,0]::real[], 1) AS r ORDER BY r.distance")"
[ "$top_id" = "1" ] || fail "local topk() returned '$top_id', expected the nearest row '1'"
echo "PASS: local track -> topk round-trip returned the nearest row" >&2

psql_pg -c "CREATE TABLE smoke_am (id bigint PRIMARY KEY, embedding vector(3))"
psql_pg -c "INSERT INTO smoke_am SELECT g, ('[' || g || ',1,0]')::vector FROM generate_series(1, 50) g"
psql_pg -c "SELECT pinecone.create_index('smoke_am', 'embedding', engine => 'native')" >/dev/null
am_query="SELECT id FROM smoke_am ORDER BY embedding <=> '[50,1,0]' LIMIT 1"
am_plan="$(PGOPTIONS='-c enable_seqscan=off' scalar "EXPLAIN (COSTS OFF) $am_query")"
case "$am_plan" in
    *smoke_am_embedding_pinecone_idx*) ;;
    *) fail "the planner did not use the pg_pinecone index: $am_plan" ;;
esac
am_id="$(PGOPTIONS='-c enable_seqscan=off' scalar "$am_query")"
[ "$am_id" = "50" ] || fail "native index scan returned '$am_id', expected the nearest row '50'"
echo "PASS: native index (access method) scan returned the nearest row" >&2

# VACUUM runs the index's bulk delete and cleanup; the index must still answer afterwards.
psql_pg -c "DELETE FROM smoke_am WHERE id = 50"
psql_pg -c "VACUUM smoke_am"
am_id="$(PGOPTIONS='-c enable_seqscan=off' scalar "$am_query")"
[ "$am_id" = "49" ] || fail "after DELETE and VACUUM the native index returned '$am_id', expected '49'"
echo "PASS: VACUUM of the native index, and the scan after it skips the deleted row" >&2

psql_pg -c "DROP TABLE smoke_am"
psql_pg -c "DROP TABLE smoke_docs"
psql_pg -c "DROP EXTENSION pg_pinecone"
[ "$(scalar "SELECT count(*) FROM pg_extension WHERE extname = 'pg_pinecone'")" = "0" ] \
    || fail "DROP EXTENSION pg_pinecone left the extension registered"
[ "$(scalar "SELECT to_regnamespace('pinecone') IS NULL")" = "t" ] \
    || fail "DROP EXTENSION pg_pinecone left the pinecone schema behind"
echo "PASS: DROP EXTENSION pg_pinecone removed the extension and its schema" >&2

echo "PASS: docker smoke succeeded for $IMAGE" >&2
