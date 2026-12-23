#!/usr/bin/env bash
# Smoke-tests a pg_cubelet Docker image: starts it with pg_cubelet preloaded, then
# creates the extensions and runs a native index end to end (no network).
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
crate_version="$(grep -m1 '^version = ' "$REPO_ROOT/pg_cubelet/Cargo.toml" | sed -E 's/version = "(.*)"/\1/')"
echo "== docker smoke: $IMAGE (pg_cubelet $crate_version on Postgres $PG_MAJOR) ==" >&2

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

cid="$(docker run -d -e POSTGRES_PASSWORD=smoke "$IMAGE" -c shared_preload_libraries=pg_cubelet -c fsync=off)"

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
[ "$(scalar 'SHOW shared_preload_libraries')" = "pg_cubelet" ] || fail "pg_cubelet is not preloaded"
launcher=0
for _ in $(seq 1 30); do
    launcher="$(scalar "SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'pg_cubelet launcher'")"
    [ "$launcher" -ge 1 ] && break
    sleep 1
done
[ "$launcher" -ge 1 ] || fail "the pg_cubelet launcher background worker did not start"
echo "PASS: Postgres $PG_MAJOR started with pg_cubelet preloaded (launcher running)" >&2

sql() { psql_pg "$@"; }
. "$REPO_ROOT/scripts/lib/fresh-install.sh"
check_create_extension "$crate_version"
check_schema

# The amd64 image is built for x86-64-v3 (Dockerfile): cpu_paths must name what that build assumes
# and, whole, what it detects at runtime.
image_arch="$(docker image inspect --format '{{.Architecture}}' "$IMAGE")" \
    || fail "cannot inspect the image $IMAGE"
if [ "$image_arch" = amd64 ]; then
    cpu_paths="$(scalar "SELECT detail FROM cubelet.doctor() WHERE check_name = 'cpu_paths'")"
    cpu_parts="$(printf '%s\n' "${cpu_paths//; /$'\n'}")"
    for want in \
        "built assuming at least SSE4.2, POPCNT, AVX, AVX2, FMA, F16C (on a CPU without them the library crashes Postgres)" \
        "features detected at runtime: AVX-512F, AVX-512BW, AVX-512 VPOPCNTDQ"; do
        printf '%s\n' "$cpu_parts" | grep -Fxq -- "$want" \
            || fail "cpu_paths lacks '$want' for the x86-64-v3 build: $cpu_paths"
    done
    echo "PASS: cpu_paths names what the x86-64-v3 build assumes and what it detects at runtime" >&2
else
    echo "SKIP: the x86-64-v3 cpu_paths check (image architecture '$image_arch')" >&2
fi

check_native_scan smoke_am
am_query="SELECT id FROM smoke_am ORDER BY embedding <=> '[50,1,0]' LIMIT 1"

# VACUUM runs the index's bulk delete and cleanup; the index must still answer afterwards.
psql_pg -c "DELETE FROM smoke_am WHERE id = 50"
psql_pg -c "VACUUM smoke_am"
am_id="$(PGOPTIONS='-c enable_seqscan=off' scalar "$am_query")"
[ "$am_id" = "49" ] || fail "after DELETE and VACUUM the native index returned '$am_id', expected '49'"
echo "PASS: VACUUM of the native index, and the scan after it skips the deleted row" >&2

# The insert that warns of an outgrown flat index asks the worker for a round, which a database gets once
# per nap. Under a ten-minute nap only the ask explains a rebuild within seconds by the napping worker;
# then, under a ten-second nap and its 100 s respawn cooldown, a rebuild by a worker spawned for it.
workers="SELECT count(*) FROM pg_stat_activity WHERE backend_type LIKE 'pg_cubelet worker%'"
worker_pid="SELECT coalesce(max(pid), 0) FROM pg_stat_activity WHERE backend_type LIKE 'pg_cubelet worker%'"
# <milliseconds>: the launcher's and the workers' nap from their next one on.
set_naptime() {
    psql_pg -c "ALTER SYSTEM SET cubelet.worker_naptime_ms = $1"
    psql_pg -c "SELECT pg_reload_conf()" >/dev/null
}
end_workers() {
    psql_pg -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE backend_type LIKE 'pg_cubelet worker%'" >/dev/null
    for _ in $(seq 1 30); do
        [ "$(scalar "$workers")" = 0 ] && return 0
        sleep 1
    done
    fail "a pg_cubelet worker still runs after its termination"
}
# <table>: a flat index under a threshold of 100, statistics of 150 rows, then its 200th row.
outgrow() {
    psql_pg -c "CREATE TABLE $1 (id bigint PRIMARY KEY, embedding vector(3))" \
        && psql_pg -c "CREATE INDEX $1_idx ON $1 USING cubelet (embedding vector_l2_ops) WITH (small_n_threshold = 100)" \
        && psql_pg -c "INSERT INTO $1 SELECT g, ('[' || g || ',1,0]')::vector FROM generate_series(1, 150) g" \
        && psql_pg -c "ANALYZE $1" \
        && PGOPTIONS='-c client_min_messages=error' \
            psql_pg -c "INSERT INTO $1 SELECT g, ('[' || g || ',1,0]')::vector FROM generate_series(151, 200) g"
}
# <table>: waits for the worker's rebuild of its index.
await_rebuild() {
    local rebuilt="SELECT count(*) FROM cubelet.index_maintenance WHERE index_relid = '$1_idx'::regclass AND last_maintained_at IS NOT NULL"
    for _ in $(seq 1 30); do
        [ "$(scalar "$rebuilt")" = 1 ] && return 0
        sleep 1
    done
    return 1
}
# Says what the worker saw of a rebuild that did not come, then fails.
fail_unrebuilt() {
    psql_pg -c "SELECT * FROM cubelet.maintenance_status()" >&2 || true
    psql_pg -c "SELECT pid, backend_type, wait_event FROM pg_stat_activity WHERE backend_type LIKE 'pg_cubelet%'" >&2 \
        || true
    fail "$@"
}
# A worker the launcher tracks, with a full life ahead: the one it respawns after a ten-second cooldown.
set_naptime 1000
end_workers
for _ in $(seq 1 40); do
    [ "$(scalar "$workers")" != 0 ] && break
    sleep 1
done
set_naptime 600000
# The one-second naps end; the next ones last ten minutes.
sleep 3
napping="$(scalar "$worker_pid")"
[ "$napping" != 0 ] || fail "the launcher respawned no worker after the cooldown"
outgrow smoke_woken || fail "could not outgrow smoke_woken_idx"
await_rebuild smoke_woken || fail_unrebuilt "the napping worker was not woken for the insert that outgrew smoke_woken_idx"
woken="$(scalar "$worker_pid")"
[ "$woken" != 0 ] || fail "the worker that rebuilt smoke_woken_idx is gone"
[ "$woken" = "$napping" ] || fail "smoke_woken_idx was rebuilt by worker $woken, not by the napping $napping"
end_workers
# The launcher finds the worker gone and respawns none for 100 s, but for an ask, which the database is
# due again ten seconds after its last.
set_naptime 10000
sleep 11
outgrow smoke_spawned || fail "could not outgrow smoke_spawned_idx"
await_rebuild smoke_spawned || fail_unrebuilt "no worker was spawned for the insert that outgrew smoke_spawned_idx"
[ "$(scalar "$worker_pid")" != 0 ] || fail "the worker that rebuilt smoke_spawned_idx is gone"
echo "PASS: the insert that outgrows a flat index gets a napping worker woken, and one spawned, to rebuild it" >&2
psql_pg -c "DROP TABLE smoke_spawned, smoke_woken"
psql_pg -c "ALTER SYSTEM RESET cubelet.worker_naptime_ms"
psql_pg -c "SELECT pg_reload_conf()" >/dev/null

# A terminated launcher comes back and serves a database. Its worker does not keep that from being dropped, and
# a DROP EXTENSION ends it without an ERROR. Only here does the launcher spawn workers: the pg_tests turn
# them off.
psql_drop() {
    docker exec -e PGPASSWORD=smoke -e PGOPTIONS='-c client_min_messages=error' "$cid" \
        psql -X -q -h 127.0.0.1 -U postgres -d smoke_drop -v ON_ERROR_STOP=1 "$@"
}
# <query> <value> <what>: waits for the query to return the value.
await() {
    for _ in $(seq 1 60); do
        [ "$(scalar "$1")" = "$2" ] && return 0
        sleep 1
    done
    fail "$3"
}
launcher_pid="SELECT coalesce(max(pid), 0) FROM pg_stat_activity WHERE backend_type = 'pg_cubelet launcher'"
launcher_ok="SELECT detail = 'launcher running' FROM cubelet.doctor() WHERE check_name = 'worker'"
in_drop="FROM pg_stat_activity WHERE datname = 'smoke_drop' AND backend_type LIKE 'pg_cubelet worker%'"
napping_in_drop="SELECT count(*) $in_drop AND wait_event = 'Extension'"
psql_pg -c "CREATE DATABASE smoke_drop ALLOW_CONNECTIONS false"
old_launcher="$(scalar "$launcher_pid")"
[ "$old_launcher" != 0 ] || fail "no launcher to terminate"
await "$launcher_ok" t "doctor() does not see the launcher"
psql_pg -c "SELECT pg_terminate_backend($old_launcher)" >/dev/null
await "SELECT ($launcher_pid) NOT IN (0, $old_launcher)" t "the terminated launcher did not come back"
await "$launcher_ok" t "doctor() does not see the launcher that came back"
# Off, so that no worker comes before the extension; doctor() sees that the launcher does nothing.
psql_pg -c "ALTER SYSTEM SET cubelet.worker_enabled = off"
psql_pg -c "SELECT pg_reload_conf()" >/dev/null
await "$launcher_ok" f "doctor() still sees a launcher that is off"
psql_pg -c "ALTER DATABASE smoke_drop ALLOW_CONNECTIONS true"
psql_drop -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_cubelet"
psql_pg -c "ALTER SYSTEM RESET cubelet.worker_enabled"
psql_pg -c "SELECT pg_reload_conf()" >/dev/null
await "$napping_in_drop" 1 "no worker serves smoke_drop"
psql_drop -c "DROP EXTENSION pg_cubelet"
await "SELECT count(*) $in_drop" 0 "the worker outlived its extension"
server_log="$(docker logs "$cid" 2>&1)"
grep -q "pg_cubelet worker: the extension was dropped" <<<"$server_log" \
    || fail "the worker did not see that its extension was dropped"
if grep "ERROR:.*cubelet.*does not exist" <<<"$server_log" >&2; then
    fail "the worker looked for the dropped extension"
fi
psql_drop -c "CREATE EXTENSION pg_cubelet"
await "$napping_in_drop" 1 "no worker serves smoke_drop again"
psql_pg -c "DROP DATABASE smoke_drop" || fail "the worker kept smoke_drop from being dropped"
echo "PASS: a terminated launcher comes back; its workers let their database and extension be dropped" >&2

psql_pg -c "DROP TABLE smoke_am"
psql_pg -c "DROP EXTENSION pg_cubelet"
[ "$(scalar "SELECT count(*) FROM pg_extension WHERE extname = 'pg_cubelet'")" = "0" ] \
    || fail "DROP EXTENSION pg_cubelet left the extension registered"
[ "$(scalar "SELECT to_regnamespace('cubelet') IS NULL")" = "t" ] \
    || fail "DROP EXTENSION pg_cubelet left the cubelet schema behind"
echo "PASS: DROP EXTENSION pg_cubelet removed the extension and its schema" >&2

echo "PASS: docker smoke succeeded for $IMAGE" >&2
