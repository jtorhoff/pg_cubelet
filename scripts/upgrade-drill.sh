#!/usr/bin/env bash
# In-place upgrade drill (docs/contributing.md): installs release <base-tag> from its tarball, loads a fixture
# (a clustered native index with a filter column and a maintenance schedule, and a native index create_index
# built), builds this tree with `cargo pgrx package`, restarts onto it, runs ALTER EXTENSION pg_pinecone UPDATE
# and proves the result equals a fresh install of this tree (pg_dump of the extension's objects, normalized)
# and still works. The native indexes keep the format word the base wrote and are never rebuilt.
# From a base before 0.14.0 the fixture also holds what 0.14.0 removed (an hnsw index create_index built, a
# track()ed table): the hnsw index stays a plain pgvector index. In the window between restart and update the
# old create_index signature builds native and refuses another engine, a write to a table the base still syncs
# fails with the way out, the old doctor() answers, and the update refuses while state that needs Pinecone is left.
#   ./scripts/upgrade-drill.sh <base-tag> [pg_config]
# Exits non-zero on the first difference. Needs gh (tarball download), cargo-pgrx and python3. Replaces
# pg_pinecone files in <pg_config>'s pkglibdir/sharedir (via sudo if needed): never aim it at a live server.
# The usual base is `scripts/upgrade/pick-base.py derive` (the latest release below this tree's version); the
# drill refuses a base without an upgrade script path to this tree.
# Env: UPGRADE_ORDER = restart-first (default: restart onto the new library, whose worker idles until the
# UPDATE) or update-first (UPDATE while the old library still runs, then restart; local only: it fails once a
# script creates a C function the preloaded library lacks); UPGRADE_BASE_DIR (tarball cache, default
# /tmp/pg_pinecone-upgrade-base); UPGRADE_BASE_TARBALL (use this file); UPGRADE_ALLOW_UNVERIFIED=1 (accept a
# base tarball without its .sha256, local only); UPGRADE_KEEP=1 (keep the scratch dir); UPGRADE_PACKAGE_FLAGS
# (`cargo pgrx package` flags, --debug).
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 <base-tag> [pg_config]" >&2
    exit 2
fi
BASE_TAG="$1"
PG_CONFIG="${2:-$(command -v pg_config || true)}"
[ -x "$PG_CONFIG" ] || { echo "FAIL: pg_config is not executable: ${PG_CONFIG:-<none on PATH>}" >&2; exit 2; }

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
UPGRADE_DIR="$HERE/upgrade"
CACHE="${UPGRADE_BASE_DIR:-/tmp/pg_pinecone-upgrade-base}"

BINDIR="$("$PG_CONFIG" --bindir)"
PKGLIBDIR="$("$PG_CONFIG" --pkglibdir)"
EXTDIR="$("$PG_CONFIG" --sharedir)/extension"
PG_VERSION="$("$PG_CONFIG" --version)"
PG_MAJOR="$(printf '%s' "$PG_VERSION" | sed -E 's/^PostgreSQL ([0-9]+).*/\1/')"
HEAD_VERSION="$(grep -m1 '^version = ' "$REPO_ROOT/pg_pinecone/Cargo.toml" | sed -E 's/version = "(.*)"/\1/')"
BASE_VERSION="${BASE_TAG#v}"
check_error="$(python3 "$UPGRADE_DIR/pick-base.py" check "$BASE_TAG" 2>&1)" || { echo "FAIL: $check_error" >&2; exit 1; }

case "$(uname -s)" in
    Linux) OS=linux ;;
    Darwin) OS=darwin ;;
    *) echo "FAIL: unsupported OS $(uname -s)" >&2; exit 2 ;;
esac
case "$(uname -m)" in
    x86_64 | amd64) ARCH=x86_64 ;;
    arm64 | aarch64) ARCH=arm64 ;;
    *) echo "FAIL: unsupported CPU $(uname -m)" >&2; exit 2 ;;
esac
version_lt() {
    [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" = "$1" ]
}
# A base before 0.14.0 still has the engines 0.14.0 removed.
OLD_ENGINES=0
! version_lt "$BASE_VERSION" 0.14.0 || OLD_ENGINES=1
ASSET="pg_pinecone-$BASE_VERSION-pg$PG_MAJOR-$OS-$ARCH.tar.gz"
TARBALL="${UPGRADE_BASE_TARBALL:-$CACHE/$BASE_TAG/$ASSET}"

WORK="$(mktemp -d /tmp/pg_pinecone-upgrade-drill.XXXXXX)"
PGDATA="$WORK/data"
SOCK="$WORK/sock"
PG_LOG="$WORK/postgres.log"
HEAD_PKG="$WORK/head-package"
DRILL_DB=drill
FRESH_DB=fresh
mkdir -p "$SOCK" "$WORK/stage"

PG_PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
pg_started=0

cleanup() {
    local status=$?
    set +e
    [ "$pg_started" -eq 1 ] && "$BINDIR/pg_ctl" -D "$PGDATA" -m immediate stop >/dev/null 2>&1
    if [ "$status" -ne 0 ]; then
        echo "---- postgres log (tail) ----" >&2
        tail -n 40 "$PG_LOG" >&2 2>/dev/null
        echo "FAIL: scratch dir kept for inspection: $WORK" >&2
    elif [ "${UPGRADE_KEEP:-0}" != 1 ]; then
        rm -rf "$WORK"
    fi
    exit "$status"
}
trap cleanup EXIT

step() { echo "== $*" >&2; }
pass() { echo "PASS: $*" >&2; }
fail() { echo "FAIL: $*" >&2; exit 1; }

psql_db() {
    local db="$1"
    shift
    "$BINDIR/psql" -X -q -At -h "$SOCK" -p "$PG_PORT" -U postgres -d "$db" -v ON_ERROR_STOP=1 "$@"
}
sql() { psql_db "$DRILL_DB" "$@"; }
scalar() { sql -c "$1"; }

SUDO=""
if [ ! -w "$PKGLIBDIR" ] || [ ! -w "$EXTDIR" ]; then
    SUDO="sudo"
fi

fetch_base() {
    if [ ! -f "$TARBALL" ]; then
        mkdir -p "$(dirname "$TARBALL")"
        (cd "$REPO_ROOT" && gh release download "$BASE_TAG" -p "$ASSET" -p "$ASSET.sha256" -D "$(dirname "$TARBALL")" --clobber) \
            || fail "could not download $ASSET of $BASE_TAG (gh release download)"
    fi
    # Same release, same channel as the tarball: this catches a corrupt download, not a tampered release.
    if [ -f "$TARBALL.sha256" ]; then
        if command -v sha256sum >/dev/null 2>&1; then check=(sha256sum -c); else check=(shasum -a 256 -c); fi
        (cd "$(dirname "$TARBALL")" && "${check[@]}" "$(basename "$TARBALL").sha256" >/dev/null) \
            || fail "checksum mismatch for $TARBALL"
    elif [ "${UPGRADE_ALLOW_UNVERIFIED:-0}" = 1 ]; then
        echo "WARN: no $(basename "$TARBALL").sha256: $TARBALL is NOT checksum-verified (UPGRADE_ALLOW_UNVERIFIED=1)" >&2
    else
        fail "no $(basename "$TARBALL").sha256 next to $TARBALL, so the base is unverified (UPGRADE_ALLOW_UNVERIFIED=1 accepts that)"
    fi
}

find_one() {
    local root="$1" what="$2" found count
    shift 2
    found="$(find "$root" -type f "$@")"
    count="$(printf '%s' "$found" | grep -c . || true)"
    [ "$count" -eq 1 ] || fail "expected exactly one $what in ${root##*/}, found $count"
    printf '%s\n' "$found"
}

# rm first: the running server keeps the old inode mapped, an in-place overwrite would crash it
put() {
    local mode="$1" src="$2" destdir="$3"
    $SUDO rm -f "$destdir/$(basename "$src")"
    $SUDO install -m "$mode" "$src" "$destdir/"
}

install_base() {
    tar -xzf "$TARBALL" -C "$WORK/stage"
    local lib control installed
    lib="$(find_one "$WORK/stage" 'pg_pinecone shared library' \( -name pg_pinecone.so -o -name pg_pinecone.dylib \))"
    control="$(find_one "$WORK/stage" 'pg_pinecone.control' -name pg_pinecone.control)"
    installed="$(sed -n "s/^default_version *= *'\(.*\)'.*/\1/p" "$control")"
    [ "$installed" = "$BASE_VERSION" ] || fail "$ASSET is pg_pinecone $installed, not $BASE_VERSION"
    $SUDO rm -f "$PKGLIBDIR"/pg_pinecone.so "$PKGLIBDIR"/pg_pinecone.dylib "$EXTDIR"/pg_pinecone.control "$EXTDIR"/pg_pinecone--*.sql
    put 755 "$lib" "$PKGLIBDIR"
    put 644 "$control" "$EXTDIR"
    while read -r script; do
        put 644 "$script" "$EXTDIR"
    done < <(find "$WORK/stage" -type f -name 'pg_pinecone--*.sql')
    $SUDO "$HERE/install-pgvector.sh" "$PG_CONFIG" >/dev/null 2>&1 || fail "pgvector is not installed for $PG_CONFIG"
}

build_head() {
    # shellcheck disable=SC2086
    (cd "$REPO_ROOT/pg_pinecone" && cargo pgrx package --pg-config "$PG_CONFIG" --out-dir "$HEAD_PKG" ${UPGRADE_PACKAGE_FLAGS:---debug}) \
        > "$WORK/package-head.log" 2>&1 \
        || { tail -n 30 "$WORK/package-head.log" >&2; fail "cargo pgrx package of this tree failed"; }
}

start_pg() {
    "$BINDIR/pg_ctl" -D "$PGDATA" -l "$PG_LOG" -w -t 60 start >/dev/null
    pg_started=1
}

stop_pg() {
    "$BINDIR/pg_ctl" -D "$PGDATA" -m fast -w -t 60 stop >/dev/null
    pg_started=0
}

restart_pg() {
    stop_pg
    start_pg
}

init_cluster() {
    "$BINDIR/initdb" -D "$PGDATA" -U postgres -A trust -E UTF8 --locale=C --no-sync >/dev/null
    cat >> "$PGDATA/postgresql.conf" <<CONF
port = $PG_PORT
listen_addresses = ''
unix_socket_directories = '$SOCK'
shared_preload_libraries = 'pg_pinecone'
pinecone.worker_naptime_ms = 200
fsync = off
CONF
}

QUERY_VECTOR="'[1,2,3,4,5,6,7,8]'"

load_fixture() {
    sql -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_pinecone" -c "CREATE EXTENSION pageinspect" >/dev/null
    sql >/dev/null <<'SQL'
CREATE SCHEMA fx;
CREATE TABLE fx.t_nat (id bigint PRIMARY KEY, tenant_id int NOT NULL, embedding vector(8));
INSERT INTO fx.t_nat
  SELECT g, g % 4, (SELECT array_agg(((g*37 + k*k*11 + g*k) % 211 - 105)::float4 + 0.01*k) FROM generate_series(1,8) k)::vector
  FROM generate_series(1,600) g;
CREATE TABLE fx.t_dflt (id bigint PRIMARY KEY, embedding vector(8));
INSERT INTO fx.t_dflt
  SELECT g, (SELECT array_agg(((g*17 + k*7) % 23 - 11)::float4 + 0.01*k) FROM generate_series(1,8) k)::vector
  FROM generate_series(1,200) g;
CREATE INDEX t_nat_idx ON fx.t_nat USING pinecone (embedding vector_cosine_ops, tenant_id int4_ops) WITH (mode = 'local', small_n_threshold = 50);
SELECT pinecone.schedule_maintenance('fx.t_nat_idx', 0.2);
SELECT pinecone.create_index('fx.t_dflt', 'embedding');
SQL
    [ "$OLD_ENGINES" = 1 ] || return 0
    sql >/dev/null <<'SQL'
CREATE TABLE fx.t_hnsw (id bigint PRIMARY KEY, embedding vector(8));
INSERT INTO fx.t_hnsw
  SELECT g, (SELECT array_agg(((g*13 + k*5) % 31 - 15)::float4 + 0.01*k) FROM generate_series(1,8) k)::vector
  FROM generate_series(1,200) g;
CREATE TABLE fx.t_loc (id bigint PRIMARY KEY, embedding vector(8));
INSERT INTO fx.t_loc
  SELECT g, (SELECT array_agg(((g*11 + k*3) % 29 - 14)::float4 + 0.01*k) FROM generate_series(1,8) k)::vector
  FROM generate_series(1,60) g;
SELECT pinecone.create_index('fx.t_hnsw', 'embedding', engine => 'pgvector');  -- hnsw, with a registry row
SELECT pinecone.track('fx.t_loc');                                             -- a registry row, no index
SQL
}

fixture_schema() {
    "$BINDIR/pg_dump" -h "$SOCK" -p "$PG_PORT" -U postgres -d "$DRILL_DB" --schema-only -n fx > "$1.raw"
    python3 "$UPGRADE_DIR/normalize-dump.py" "$1.raw" > "$1"
}

# The access method's metapage format word (local/metapage.rs FORMAT_OFFSET): the last word of the payload,
# after the 24-byte page header.
FORMAT_WORD_AT=108
# What a build by this tree writes there: format 3 in the low byte and the list page layout (1) in the next
# (local/metapage.rs Stored::CURRENT), 3 + 256.
HEAD_FORMAT_WORD=259
NATIVE_INDEXES="fx.t_nat_idx fx.t_dflt_embedding_pinecone_idx"

format_word() {
    sql -c "SELECT get_byte(p, $FORMAT_WORD_AT) + (get_byte(p, $FORMAT_WORD_AT + 1) << 8)
        + (get_byte(p, $FORMAT_WORD_AT + 2) << 16) + (get_byte(p, $FORMAT_WORD_AT + 3) << 24)
        FROM get_raw_page('$1', 'main', 0) p"
}

index_format_of() {
    scalar "SELECT format('%s|%s', format_version, readable) FROM pinecone.index_format('$1')"
}

# The access methods of a table's indexes other than its primary key, e.g. `hnsw` or `pinecone`.
index_ams() {
    scalar "SELECT coalesce(string_agg(a.amname, ',' ORDER BY a.amname), '') FROM pg_index i
        JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_am a ON a.oid = c.relam
        WHERE i.indrelid = '$1'::regclass AND NOT i.indisprimary"
}

# pg_class.relfilenode of the indexes the base built: REINDEX changes it, and the update must not rebuild any.
index_files() {
    scalar "SELECT string_agg(relname || ':' || relfilenode, ',' ORDER BY relname) FROM pg_class
        WHERE relnamespace = 'fx'::regnamespace AND relkind = 'i' AND relname NOT LIKE '%_pkey'"
}

calibration() {
    scalar "SELECT row(i.*) FROM pinecone.index_calibration('fx.t_nat_idx') i"
}

# What each index answers, and the plan that uses it: equal before the restart, in the window and after the update.
snapshot() {
    local dir="$WORK/$1" plan lane
    mkdir -p "$dir"
    sql -c "SELECT index_name || ' ' || drift_threshold FROM pinecone.maintenance_status() ORDER BY 1" > "$dir/maintenance.txt"
    {
        echo "== native, filtered"
        PGOPTIONS='-c enable_seqscan=off' sql -c "SELECT id FROM fx.t_nat WHERE tenant_id = 2 ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5"
        echo "== native, create_index"
        PGOPTIONS='-c enable_seqscan=off' sql -c "SELECT id FROM fx.t_dflt ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5"
        if [ "$OLD_ENGINES" = 1 ]; then
            echo "== hnsw"
            PGOPTIONS='-c enable_seqscan=off' sql -c "SELECT id FROM fx.t_hnsw ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5"
        fi
    } > "$dir/searches.txt"
    awk '/^==/ { if (seen && rows != 5) bad = 1; seen = 1; rows = 0; next } { rows++ } END { exit (bad || rows != 5) }' "$dir/searches.txt" \
        || { cat "$dir/searches.txt" >&2; fail "$1: a search did not return 5 rows"; }
    local lanes=("fx.t_nat WHERE tenant_id = 2|t_nat_idx" "fx.t_dflt|t_dflt_embedding_pinecone_idx")
    [ "$OLD_ENGINES" = 0 ] || lanes+=("fx.t_hnsw|t_hnsw_embedding_pinecone_idx")
    for lane in "${lanes[@]}"; do
        plan="$(PGOPTIONS='-c enable_seqscan=off' sql -c "EXPLAIN (COSTS OFF) SELECT id FROM ${lane%%|*} ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5")"
        grep -q "Index Scan using ${lane##*|}" <<< "$plan" || fail "$1: the planner does not use ${lane##*|}: $plan"
    done
    fixture_schema "$dir/fixture-schema.txt"
    for object in "INDEX fx.t_nat_idx" "INDEX fx.t_dflt_embedding_pinecone_idx"; do
        grep -q "^== $object\$" "$dir/fixture-schema.txt" || fail "$1: the dump of the fixture schema lacks $object"
    done
}

assert_same_snapshot() {
    local what="$1" f
    for f in maintenance.txt searches.txt fixture-schema.txt; do
        diff -u "$WORK/before/$f" "$WORK/$what/$f" > "$WORK/$what/$f.diff" \
            || { cat "$WORK/$what/$f.diff" >&2; fail "$what: $f differs from the pre-upgrade snapshot"; }
    done
    pass "$what: maintenance_status(), every search, its plan and the fixture's schema equal the pre-upgrade snapshot"
}

dump_catalog() {
    local db="$1" out="$2"
    # --binary-upgrade is the only mode in which pg_dump prints an extension's member objects
    "$BINDIR/pg_dump" -h "$SOCK" -p "$PG_PORT" -U postgres -d "$db" --schema-only --binary-upgrade -e pg_pinecone -N fx > "$out.raw"
    python3 "$UPGRADE_DIR/normalize-dump.py" "$out.raw" > "$out"
    psql_db "$db" -c "SELECT 'extconfig: ' || coalesce(string_agg(c::regclass::text || ' [' || coalesce(cond, '') || ']', ', '
        ORDER BY c::regclass::text), '') FROM pg_extension e, unnest(e.extconfig, e.extcondition) AS u(c, cond)
        WHERE e.extname = 'pg_pinecone'" >> "$out"
    psql_db "$db" -c "SELECT 'comment: ' || obj_description(oid, 'pg_extension') FROM pg_extension WHERE extname = 'pg_pinecone'" >> "$out"
}

assert_same_catalog() {
    psql_db postgres -c "CREATE DATABASE $FRESH_DB" >/dev/null
    psql_db "$FRESH_DB" -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_pinecone" >/dev/null
    dump_catalog "$FRESH_DB" "$WORK/catalog-fresh.txt"
    dump_catalog "$DRILL_DB" "$WORK/catalog-upgraded.txt"
    [ "$(grep -c '^== ' "$WORK/catalog-fresh.txt")" -gt 20 ] || fail "the extension dump of the fresh database is implausibly small"
    diff -u "$WORK/catalog-fresh.txt" "$WORK/catalog-upgraded.txt" > "$WORK/catalog.diff" \
        || { head -n 80 "$WORK/catalog.diff" >&2; fail "the upgraded catalog differs from a fresh install of $HEAD_VERSION (full diff: $WORK/catalog.diff)"; }
    pass "the upgraded catalog equals a fresh install of $HEAD_VERSION ($(grep -c '^== ' "$WORK/catalog-fresh.txt") extension objects, pg_dump --schema-only normalized, extconfig and comment)"
}

assert_worker_version() {
    local compiled installed idle
    IFS='|' read -r compiled installed idle <<< "$(scalar "SELECT compiled, installed, idle FROM pinecone.worker_version()")"
    [ "$compiled|$installed|$idle" = "$1|$2|$3" ] \
        || fail "worker_version() is $compiled|$installed|idle=$idle, expected $1|$2|idle=$3"
    pass "worker_version(): compiled $compiled, installed $installed, idle $idle"
}

# expect_error <sqlstate> <text> <sql>: the statement fails with that SQLSTATE and message text.
expect_error() {
    local state="$1" text="$2" out
    if out="$(sql -v VERBOSITY=verbose -c "$3" 2>&1)"; then
        fail "expected $state ($text), but it succeeded: $3"
    fi
    if ! grep -q "ERROR:  $state: " <<< "$out" || ! grep -qF -- "$text" <<< "$out"; then
        fail "expected $state with \"$text\" from: $3; got: $out"
    fi
}

# The native indexes stay readable (format 3), keep their format word and calibration, and VACUUM and
# maintenance_status() stay quiet: nothing to rebuild.
assert_native_current() {
    local label="$1" index out
    for index in $NATIVE_INDEXES; do
        [ "$(index_format_of "$index")" = "3|t" ] || fail "$label: $index is $(index_format_of "$index"), not 3|t"
        [ "$(format_word "$index")" = "$HEAD_FORMAT_WORD" ] || fail "$label: the format word of $index changed"
    done
    [ "$(calibration)" = "$CALIB_BEFORE" ] || fail "$label: the calibration of fx.t_nat_idx changed: $CALIB_BEFORE -> $(calibration)"
    out="$(sql -c "VACUUM fx.t_nat" -c "VACUUM fx.t_dflt" -c "SELECT * FROM pinecone.maintenance_status()" 2>&1)" \
        || fail "$label: VACUUM or maintenance_status() failed: $out"
    ! grep -q '^WARNING:' <<< "$out" || fail "$label: a native index drew a WARNING: $out"
    [ "$(index_files)" = "$INDEX_FILES_BEFORE" ] || fail "$label: an index the base built was rebuilt: $INDEX_FILES_BEFORE -> $(index_files)"
    pass "$label: the native indexes $BASE_VERSION built stay readable (format 3, same word, calibration and relfilenode; VACUUM is quiet)"
}

# In the window the old catalog's create_index (0.13.0's ten arguments) reaches this library: it builds native
# and refuses another engine. Its index is dropped again, so the fixture is what the base left.
assert_window_create_index() {
    sql -c "CREATE TABLE fx.t_win (id bigint PRIMARY KEY, embedding vector(8))" -c "INSERT INTO fx.t_win SELECT * FROM fx.t_dflt" \
        -c "SELECT pinecone.create_index('fx.t_win', 'embedding')" >/dev/null
    [ "$(index_ams fx.t_win)" = pinecone ] || fail "in the window, create_index built '$(index_ams fx.t_win)', not a native index"
    [ "$(index_format_of fx.t_win_embedding_pinecone_idx)" = "3|t" ] || fail "in the window, create_index's index is not format 3"
    expect_error 0A000 "serves only the native engine (engine 'pgvector')" \
        "SELECT pinecone.create_index('fx.t_win', 'embedding', engine => 'pgvector', index_name => 't_win_hnsw')"
    sql -c "DROP TABLE fx.t_win" >/dev/null
    pass "in the window: 0.13.0's create_index signature builds a native index and refuses engine => 'pgvector' (0A000)"
}

# A table 0.13.0 synced to Pinecone keeps its triggers until the update refuses to run over it; from the restart
# on, its writes fail with the way out. promote() needs Pinecone, so the drill installs its trigger by hand.
assert_window_sync_trigger() {
    sql >/dev/null <<'SQL'
CREATE SCHEMA wx;
CREATE TABLE wx.t_sync (id bigint PRIMARY KEY, embedding vector(8));
CREATE TRIGGER pg_pinecone_sync_ins AFTER INSERT ON wx.t_sync REFERENCING NEW TABLE AS new_table
    FOR EACH STATEMENT EXECUTE FUNCTION pinecone._sync_trigger();
SQL
    expect_error 0A000 "pg_pinecone 0.14.0 removed the remote engine, but table wx.t_sync is still synced to Pinecone" \
        "INSERT INTO wx.t_sync VALUES (1, $QUERY_VECTOR)"
    sql -c "DROP SCHEMA wx CASCADE" >/dev/null
    pass "in the window: a write to a table 0.13.0 still synced fails with the way out (0A000)"
}

# 0.13.0's doctor(remote) reaches the C symbol it shipped with; its version row asks for the update.
assert_window_doctor() {
    [ "$(scalar "SELECT to_regprocedure('pinecone.doctor(boolean)') IS NOT NULL")" = t ] || return 0
    [ "$(scalar "SELECT status || ': ' || detail FROM pinecone.doctor() WHERE check_name = 'version'")" \
        = "warn: library $HEAD_VERSION, catalog $BASE_VERSION" ] \
        || fail "in the window, 0.13.0's pinecone.doctor() answered: $(sql -c "SELECT * FROM pinecone.doctor()" 2>&1)"
    pass "in the window: 0.13.0's doctor() answers and its version row asks for the update"
}

# The update refuses while 0.13.0 still syncs a table or holds queued work, names what is left and changes nothing;
# rows of a dropped table do not count. The drill fakes that state in the old catalog.
assert_update_guard() {
    local out
    sql >/dev/null <<'SQL'
CREATE TABLE fx.t_drop (id bigint PRIMARY KEY, embedding vector(8));
INSERT INTO pinecone.tables
  SELECT (jsonb_populate_record(t, jsonb_build_object('relid', 'fx.t_drop'))).* FROM pinecone.tables t
   WHERE relid = 'fx.t_loc'::regclass;
UPDATE pinecone.tables SET mode = 'remote' WHERE relid IN ('fx.t_loc'::regclass, 'fx.t_drop'::regclass);
INSERT INTO pinecone.outbox (relid, op) VALUES ('fx.t_loc', 'upsert'), ('fx.t_drop', 'delete');
DROP TABLE fx.t_drop;
SQL
    [ "$(scalar "SELECT count(*) FROM pinecone.tables WHERE NOT EXISTS (SELECT 1 FROM pg_class c WHERE c.oid = relid::oid)")" = 1 ] \
        || fail "the 0.13.0 catalog did not keep the registry row of the dropped table"
    if out="$(sql -v VERBOSITY=verbose -c "ALTER EXTENSION pg_pinecone UPDATE" 2>&1)"; then
        fail "ALTER EXTENSION pg_pinecone UPDATE ran over a synced table and a queued write"
    fi
    grep -qF "ERROR:  55000: pg_pinecone 0.14.0 serves only the native engine: tables synced to Pinecone: fx.t_loc; 1 queued writes (pinecone.outbox)" <<< "$out" \
        || fail "the update refused with the wrong message: $out"
    [ "$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'")" = "$BASE_VERSION" ] \
        || fail "the refused update changed the extension version"
    sql -c "UPDATE pinecone.tables SET mode = 'local' WHERE relid = 'fx.t_loc'::regclass" \
        -c "DELETE FROM pinecone.outbox WHERE relid = 'fx.t_loc'::regclass" >/dev/null
    pass "the update refuses a synced table and a queued write (55000, naming them, nothing changed); a dropped table's rows do not count"
}

# After the update from a base before 0.14.0: the registry and queues are gone and the hnsw index create_index
# built is a plain pgvector index (the snapshot compared its answers and plan).
assert_old_engines_gone() {
    local gone
    for gone in tables outbox doc_tables doc_outbox partitions pending_demotes pending_cleanups recover_quarantine secret _am_engine; do
        [ "$(scalar "SELECT to_regclass('pinecone.$gone') IS NULL")" = t ] || fail "the update left pinecone.$gone"
    done
    [ "$(index_ams fx.t_hnsw)" = hnsw ] || fail "the update changed fx.t_hnsw's index: $(index_ams fx.t_hnsw)"
    expect_error 42883 "function pinecone.create_index(" "SELECT pinecone.create_index('fx.t_dflt', 'embedding', engine => 'pgvector')"
    pass "after the update: the registry, queues and stored key are gone, fx.t_hnsw keeps its hnsw index, create_index has no engine"
}

# After the update: create_index builds native, and the native indexes take inserts.
assert_after_update() {
    sql -c "CREATE TABLE fx.t_new (id bigint PRIMARY KEY, embedding vector(8))" -c "INSERT INTO fx.t_new SELECT * FROM fx.t_dflt" \
        -c "SELECT pinecone.create_index('fx.t_new', 'embedding', 'l2')" >/dev/null
    [ "$(index_ams fx.t_new)" = pinecone ] || fail "create_index built '$(index_ams fx.t_new)' on fx.t_new, not a native index"
    [ "$(format_word fx.t_new_embedding_pinecone_idx)" = "$HEAD_FORMAT_WORD" ] || fail "a new native index does not store format word $HEAD_FORMAT_WORD"
    sql -c "INSERT INTO fx.t_nat SELECT 2000 + g, g % 4, '[8,7,6,5,4,3,2,1]'::vector FROM generate_series(1, 20) g" >/dev/null
    [ "$(PGOPTIONS='-c enable_seqscan=off' scalar "SELECT count(*) FROM (SELECT id FROM fx.t_nat WHERE tenant_id = 2
        ORDER BY embedding <=> '[8,7,6,5,4,3,2,1]' LIMIT 5) q WHERE id > 2000")" = 5 ] \
        || fail "the native index does not return the rows inserted after the update"
    [ "$(scalar "SELECT count(*) FROM pinecone.doctor() WHERE status = 'fail'")" = 0 ] \
        || fail "pinecone.doctor() fails after the update: $(scalar "SELECT string_agg(check_name || ': ' || detail, '; ') FROM pinecone.doctor() WHERE status = 'fail'")"
    pass "after the update: create_index builds a native index (format word $HEAD_FORMAT_WORD), the native index takes inserts, doctor() reports no failure"
}

ORDER="${UPGRADE_ORDER:-restart-first}"
case "$ORDER" in
    update-first | restart-first) ;;
    *) fail "UPGRADE_ORDER must be update-first or restart-first, not $ORDER" ;;
esac
[ "$BASE_VERSION" != "$HEAD_VERSION" ] || fail "$BASE_TAG is this tree's own version ($HEAD_VERSION): nothing to upgrade"

install_head_while_running() {
    local lib control script
    lib="$(find_one "$HEAD_PKG" 'pg_pinecone shared library' \( -name pg_pinecone.so -o -name pg_pinecone.dylib \))"
    control="$(find_one "$HEAD_PKG" 'pg_pinecone.control' -name pg_pinecone.control)"
    put 755 "$lib" "$PKGLIBDIR"
    put 644 "$control" "$EXTDIR"
    while read -r script; do
        put 644 "$script" "$EXTDIR"
    done < <(find "$HEAD_PKG" -type f -name 'pg_pinecone--*.sql')
    for script in "$REPO_ROOT"/pg_pinecone/sql/pg_pinecone--*--*.sql; do
        [ -f "$EXTDIR/${script##*/}" ] || fail "cargo pgrx package did not carry ${script##*/}"
    done
    [ -f "$EXTDIR/pg_pinecone--$HEAD_VERSION.sql" ] || fail "cargo pgrx package did not write pg_pinecone--$HEAD_VERSION.sql"
}

step "pg_pinecone $BASE_VERSION (release $ASSET) on $PG_VERSION"
fetch_base
build_head
install_base
init_cluster
start_pg
psql_db postgres -c "CREATE DATABASE $DRILL_DB" >/dev/null
load_fixture
[ "$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'")" = "$BASE_VERSION" ] \
    || fail "the fixture database is not at $BASE_VERSION"
assert_worker_version "$BASE_VERSION" "$BASE_VERSION" f
[ "$(index_ams fx.t_dflt)" = pinecone ] || fail "the base's create_index built '$(index_ams fx.t_dflt)' on fx.t_dflt, not a native index"
[ "$OLD_ENGINES" = 0 ] || [ "$(index_ams fx.t_hnsw)" = hnsw ] \
    || fail "the base's create_index(engine => 'pgvector') built '$(index_ams fx.t_hnsw)', not hnsw"
for index in $NATIVE_INDEXES; do
    # A base at an older format would leave these offline until REINDEX: give the drill that branch with the change.
    [ "$(format_word "$index")" = "$HEAD_FORMAT_WORD" ] \
        || fail "$index, built by $BASE_VERSION, stores format word $(format_word "$index"), not this tree's $HEAD_FORMAT_WORD: the drill has no branch for an older format"
done
[ "$(scalar "SELECT calib_samples >= 50 AND nprobe = calib_nprobe AND pool = calib_pool FROM pinecone.index_calibration('fx.t_nat_idx')")" = t ] \
    || fail "the native index the base built reports no calibration: $(calibration)"
CALIB_BEFORE="$(calibration)"
INDEX_FILES_BEFORE="$(index_files)"
snapshot before

step "install $HEAD_VERSION files into the running server's install ($ORDER)"
install_head_while_running
if [ "$ORDER" = restart-first ]; then
    restart_pg
    assert_worker_version "$HEAD_VERSION" "$BASE_VERSION" t
    snapshot window
    assert_same_snapshot window
    assert_native_current "in the window between restart and update"
    if [ "$OLD_ENGINES" = 1 ]; then
        assert_window_create_index
        assert_window_sync_trigger
        assert_window_doctor
        expect_error 42883 "could not find function \"status_wrapper\"" "SELECT * FROM pinecone.status()"
        pass "in the window: a function 0.14.0 removed errors until the update drops it"
        assert_update_guard
    fi
fi
sql -c "ALTER EXTENSION pg_pinecone UPDATE" >/dev/null 2> "$WORK/update.stderr" \
    || { cat "$WORK/update.stderr" >&2; fail "ALTER EXTENSION pg_pinecone UPDATE failed in $ORDER order (update-first cannot create C functions the old library lacks)"; }
[ "$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'")" = "$HEAD_VERSION" ] \
    || fail "ALTER EXTENSION pg_pinecone UPDATE did not reach $HEAD_VERSION"
! grep -q '^WARNING:' "$WORK/update.stderr" || { cat "$WORK/update.stderr" >&2; fail "the update warned"; }
pass "ALTER EXTENSION pg_pinecone UPDATE: $BASE_VERSION -> $HEAD_VERSION, no warning"
if [ "$ORDER" = update-first ]; then
    assert_worker_version "$BASE_VERSION" "$HEAD_VERSION" t
    restart_pg
fi
assert_worker_version "$HEAD_VERSION" "$HEAD_VERSION" f
snapshot after
assert_same_snapshot after
assert_same_catalog
assert_native_current "after the update"
[ "$(scalar "SELECT count(*) FROM pinecone.reindex_native_indexes(true)")" = 0 ] \
    || fail "reindex_native_indexes(dry_run => true) lists an index although every native index is at this tree's format"
[ "$OLD_ENGINES" = 0 ] || assert_old_engines_gone
assert_after_update

pass "in-place upgrade $BASE_TAG -> $HEAD_VERSION ($ORDER) on $PG_VERSION, ${SECONDS}s"
