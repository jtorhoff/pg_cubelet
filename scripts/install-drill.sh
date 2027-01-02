#!/usr/bin/env bash
# pg_cubelet fresh-install drill: a fresh `CREATE EXTENSION pg_cubelet` at the current
# crate version. In-place upgrades (from 0.1.0 on) are gated by upgrade-drill.sh.
#
# Against the shared pgrx pg19 instance this proves, end to end:
#   1. `cargo pgrx install` writes the base-install script as
#      `pg_cubelet--<crate version>.sql` into the sharedir (the release artifact's
#      filename).
#   2. `CREATE EXTENSION pg_cubelet` installs at exactly that version.
#   3. the core schema objects exist and cubelet.doctor() reports no failure.
#   4. cubelet.create_index builds a native index the planner uses and that returns
#      the nearest row (no network).
#   5. `DROP EXTENSION pg_cubelet` tears the schema down cleanly.
#
# The whole install/drill/restore sequence runs as one atomic section under the shared
# pgrx lock, and this repo's own HEAD install is restored on exit.
set -euo pipefail

LOCKED=0
for arg in "$@"; do
    case "$arg" in
        --locked) LOCKED=1 ;;
    esac
done

# Re-execs itself once under the shared pgrx lock so the whole install/drill/
# restore sequence is one atomic section against every other cooperating
# `cargo pgrx ...` invocation on this machine.
LOCK=/tmp/pg_cubelet-pgrx.lock
if [ "$LOCKED" -eq 0 ]; then
    if command -v lockf >/dev/null; then
        exec lockf -t 1800 "$LOCK" "$0" --locked "$@"
    fi
    # Linux has no lockf.
    exec flock -w 1800 "$LOCK" "$0" --locked "$@"
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PG_CUBELET_DIR="$REPO_ROOT/pg_cubelet"
PG_CONFIG="$(cd "$PG_CUBELET_DIR" && cargo pgrx info pg-config pg19)"
# pgrx's own fixed per-major-version layout (pgrx-install/ and data-19/ are
# siblings under ~/.pgrx, not nested under each other).
PGRX_HOME="${PGRX_HOME:-$HOME/.pgrx}"
PGDATA="$PGRX_HOME/data-19"

PID=$$

was_running=0
PORT=""
DBNAME=""
restore_install=0

pg_port() {
    sed -n '4p' "$PGDATA/postmaster.pid"
}

wait_for_ready() {
    local tries=0
    until psql -h 127.0.0.1 -p "$(pg_port)" -U "$(whoami)" -d postgres -c 'SELECT 1' >/dev/null 2>&1; do
        tries=$((tries + 1))
        if [ "$tries" -ge 60 ]; then
            echo "postgres never accepted connections" >&2
            return 1
        fi
        sleep 1
    done
}

# A plain `cargo pgrx install` only overwrites the `.so` *file* — an already-
# running postmaster keeps serving whatever each backend first dlopen'ed. A
# restart guarantees the newly-written `.so` is what actually gets loaded.
restart_pg() {
    cargo pgrx stop pg19
    cargo pgrx start pg19
    wait_for_ready
    PORT="$(pg_port)"
}

cleanup() {
    local status=$?
    set +e
    if [ -n "$PORT" ] && [ -n "$DBNAME" ]; then
        psql -h 127.0.0.1 -p "$PORT" -U "$(whoami)" -d postgres \
            -c "DROP DATABASE IF EXISTS \"$DBNAME\" WITH (FORCE)" >/dev/null 2>&1
    fi
    if [ "$restore_install" -eq 1 ]; then
        # Leave the shared instance's installed extension files matching this
        # repo's checked-out HEAD again (the drill only ever installs HEAD, so
        # this is a no-op reinstall — kept for symmetry with the other drills).
        (cd "$PG_CUBELET_DIR" && cargo pgrx install -c "$PG_CONFIG") >/dev/null 2>&1
    fi
    if [ "$was_running" -eq 0 ]; then
        cargo pgrx stop pg19 >/dev/null 2>&1
    fi
    exit "$status"
}
trap cleanup EXIT

if cargo pgrx status pg19 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -qi "is running"; then
    was_running=1
else
    cargo pgrx start pg19
fi
wait_for_ready
PORT="$(pg_port)"
psql_pg() { psql -h 127.0.0.1 -p "$PORT" -U "$(whoami)" -v ON_ERROR_STOP=1 "$@"; }

cur_version="$(grep -m1 '^version = ' "$PG_CUBELET_DIR/Cargo.toml" | sed -E 's/version = "(.*)"/\1/')"
if [ -z "$cur_version" ]; then
    echo "FAIL: could not read version from $PG_CUBELET_DIR/Cargo.toml" >&2
    exit 1
fi
echo "== fresh-install drill for pg_cubelet $cur_version ==" >&2

echo "== building + installing pg_cubelet $cur_version (current tree) ==" >&2
(cd "$PG_CUBELET_DIR" && cargo pgrx install -c "$PG_CONFIG")
restore_install=1
restart_pg # guarantee the just-installed .so is what's actually loaded

# 1. the base-install script the release artifact ships, named for the version.
base_install="$("$PG_CONFIG" --sharedir)/extension/pg_cubelet--$cur_version.sql"
if [ ! -f "$base_install" ]; then
    echo "FAIL: cargo pgrx install did not write pg_cubelet--$cur_version.sql (looked for $base_install)" >&2
    exit 1
fi
echo "PASS: base-install script present at $base_install" >&2

DBNAME="pg_cubelet_install_drill_$PID"
psql_pg -d postgres -c "CREATE DATABASE \"$DBNAME\""
db() { psql_pg -d "$DBNAME" "$@"; }

fail() {
    echo "FAIL: $*" >&2
    exit 1
}
sql() { db "$@"; }
. "$REPO_ROOT/scripts/lib/fresh-install.sh"

# 2. fresh CREATE EXTENSION installs at exactly the crate version.
check_create_extension "$cur_version"

# 3. core schema objects exist, and cubelet.doctor() reports no failure.
check_schema

# 4. a native index built by create_index answers through the planner (no network).
check_native_scan drill_docs

# 5. DROP EXTENSION tears the schema down cleanly. The table's index depends on the extension's
# access method, so the table goes first.
db -c "DROP TABLE drill_docs"
check_drop_extension

echo "PASS: fresh-install drill succeeded for pg_cubelet $cur_version." >&2
