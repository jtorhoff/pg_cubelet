#!/usr/bin/env bash
# In-place upgrade drill (docs/contributing.md): installs release <base-tag> from its tarball, loads a fixture
# (a clustered native index with a filter column and a maintenance schedule, and a native index create_index
# built), builds this tree with `cargo pgrx package`, restarts onto it, runs ALTER EXTENSION pg_cubelet UPDATE
# and proves the result equals a fresh install of this tree (pg_dump of the extension's objects, normalized)
# and still works. The native indexes keep the format word the base wrote and are never rebuilt.
#   ./scripts/upgrade-drill.sh <base-tag> [pg_config]
# Exits non-zero on the first difference. Needs gh (tarball download), cargo-pgrx and python3. Replaces
# pg_cubelet files in <pg_config>'s pkglibdir/sharedir (via sudo if needed): never aim it at a live server.
# The usual base is `scripts/upgrade/pick-base.py derive` (the latest release below this tree's version); the
# drill refuses a base without an upgrade script path to this tree.
# Env: UPGRADE_ORDER = restart-first (default: restart onto the new library, whose worker idles until the
# UPDATE) or update-first (UPDATE while the old library still runs, then restart; local only: it fails once a
# script creates a C function the preloaded library lacks); UPGRADE_BASE_DIR (tarball cache, default
# /tmp/pg_cubelet-upgrade-base); UPGRADE_BASE_TARBALL (use this file); UPGRADE_ALLOW_UNVERIFIED=1 (accept a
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
CACHE="${UPGRADE_BASE_DIR:-/tmp/pg_cubelet-upgrade-base}"

BINDIR="$("$PG_CONFIG" --bindir)"
PKGLIBDIR="$("$PG_CONFIG" --pkglibdir)"
EXTDIR="$("$PG_CONFIG" --sharedir)/extension"
PG_VERSION="$("$PG_CONFIG" --version)"
PG_MAJOR="$(printf '%s' "$PG_VERSION" | sed -E 's/^PostgreSQL ([0-9]+).*/\1/')"
HEAD_VERSION="$(grep -m1 '^version = ' "$REPO_ROOT/pg_cubelet/Cargo.toml" | sed -E 's/version = "(.*)"/\1/')"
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
ASSET="pg_cubelet-$BASE_VERSION-pg$PG_MAJOR-$OS-$ARCH.tar.gz"
TARBALL="${UPGRADE_BASE_TARBALL:-$CACHE/$BASE_TAG/$ASSET}"

WORK="$(mktemp -d /tmp/pg_cubelet-upgrade-drill.XXXXXX)"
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
    lib="$(find_one "$WORK/stage" 'pg_cubelet shared library' \( -name pg_cubelet.so -o -name pg_cubelet.dylib \))"
    control="$(find_one "$WORK/stage" 'pg_cubelet.control' -name pg_cubelet.control)"
    installed="$(sed -n "s/^default_version *= *'\(.*\)'.*/\1/p" "$control")"
    [ "$installed" = "$BASE_VERSION" ] || fail "$ASSET is pg_cubelet $installed, not $BASE_VERSION"
    $SUDO rm -f "$PKGLIBDIR"/pg_cubelet.so "$PKGLIBDIR"/pg_cubelet.dylib "$EXTDIR"/pg_cubelet.control "$EXTDIR"/pg_cubelet--*.sql
    put 755 "$lib" "$PKGLIBDIR"
    put 644 "$control" "$EXTDIR"
    while read -r script; do
        put 644 "$script" "$EXTDIR"
    done < <(find "$WORK/stage" -type f -name 'pg_cubelet--*.sql')
    $SUDO "$HERE/install-pgvector.sh" "$PG_CONFIG" >/dev/null 2>&1 || fail "pgvector is not installed for $PG_CONFIG"
}

build_head() {
    # shellcheck disable=SC2086
    (cd "$REPO_ROOT/pg_cubelet" && cargo pgrx package --pg-config "$PG_CONFIG" --out-dir "$HEAD_PKG" ${UPGRADE_PACKAGE_FLAGS:---debug}) \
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
shared_preload_libraries = 'pg_cubelet'
cubelet.worker_naptime_ms = 200
fsync = off
CONF
}

QUERY_VECTOR="'[1,2,3,4,5,6,7,8]'"

load_fixture() {
    sql -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_cubelet" -c "CREATE EXTENSION pageinspect" >/dev/null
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
CREATE INDEX t_nat_idx ON fx.t_nat USING cubelet (embedding vector_cosine_ops, tenant_id int4_ops) WITH (small_n_threshold = 50);
SELECT cubelet.schedule_maintenance('fx.t_nat_idx', 0.2);
SELECT cubelet.create_index('fx.t_dflt', 'embedding');
SQL
}

fixture_schema() {
    "$BINDIR/pg_dump" -h "$SOCK" -p "$PG_PORT" -U postgres -d "$DRILL_DB" --schema-only -n fx > "$1.raw"
    python3 "$UPGRADE_DIR/normalize-dump.py" "$1.raw" > "$1"
}

# The access method's metapage format word (engine/metapage/layout.rs FORMAT_OFFSET): the last word of the payload,
# after the 24-byte page header.
FORMAT_WORD_AT=108
# What a build by this tree writes there: format 3 in the low byte and the list page layout (2) in the next
# (engine/metapage/mod.rs Stored::CURRENT), 3 + 2 * 256.
HEAD_FORMAT_WORD=515
# The metapage layout tag (engine/metapage/layout.rs META_TAG): the payload's first word. It changes without the format
# word: early pg_cubelet builds wrote tag 3 with format word 515.
LAYOUT_TAG_AT=24
HEAD_LAYOUT_TAG=4
NATIVE_INDEXES="fx.t_nat_idx fx.t_dflt_embedding_cubelet_idx"

# The little-endian word at byte $2 of block 0 of index $1.
page_word() {
    sql -c "SELECT get_byte(p, $2) + (get_byte(p, $2 + 1) << 8)
        + (get_byte(p, $2 + 2) << 16) + (get_byte(p, $2 + 3) << 24)
        FROM get_raw_page('$1', 'main', 0) p"
}

format_word() {
    page_word "$1" "$FORMAT_WORD_AT"
}

layout_tag() {
    page_word "$1" "$LAYOUT_TAG_AT"
}

index_format_of() {
    scalar "SELECT format('%s|%s', format_version, readable) FROM cubelet.index_format('$1')"
}

# The access methods of a table's indexes other than its primary key, e.g. `hnsw` or `cubelet`.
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
    scalar "SELECT row(i.*) FROM cubelet.index_calibration('fx.t_nat_idx') i"
}

# What each index answers, and the plan that uses it: equal before the restart, in the window and after the update.
snapshot() {
    local dir="$WORK/$1" plan lane
    mkdir -p "$dir"
    sql -c "SELECT index_name || ' ' || drift_threshold FROM cubelet.maintenance_status() ORDER BY 1" > "$dir/maintenance.txt"
    {
        echo "== native, filtered"
        PGOPTIONS='-c enable_seqscan=off' sql -c "SELECT id FROM fx.t_nat WHERE tenant_id = 2 ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5"
        echo "== native, create_index"
        PGOPTIONS='-c enable_seqscan=off' sql -c "SELECT id FROM fx.t_dflt ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5"
    } > "$dir/searches.txt"
    awk '/^==/ { if (seen && rows != 5) bad = 1; seen = 1; rows = 0; next } { rows++ } END { exit (bad || rows != 5) }' "$dir/searches.txt" \
        || { cat "$dir/searches.txt" >&2; fail "$1: a search did not return 5 rows"; }
    local lanes=("fx.t_nat WHERE tenant_id = 2|t_nat_idx" "fx.t_dflt|t_dflt_embedding_cubelet_idx")
    for lane in "${lanes[@]}"; do
        plan="$(PGOPTIONS='-c enable_seqscan=off' sql -c "EXPLAIN (COSTS OFF) SELECT id FROM ${lane%%|*} ORDER BY embedding <=> $QUERY_VECTOR LIMIT 5")"
        grep -q "Index Scan using ${lane##*|}" <<< "$plan" || fail "$1: the planner does not use ${lane##*|}: $plan"
    done
    fixture_schema "$dir/fixture-schema.txt"
    for object in "INDEX fx.t_nat_idx" "INDEX fx.t_dflt_embedding_cubelet_idx"; do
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
    "$BINDIR/pg_dump" -h "$SOCK" -p "$PG_PORT" -U postgres -d "$db" --schema-only --binary-upgrade -e pg_cubelet -N fx > "$out.raw"
    python3 "$UPGRADE_DIR/normalize-dump.py" "$out.raw" > "$out"
    psql_db "$db" -c "SELECT 'extconfig: ' || coalesce(string_agg(c::regclass::text || ' [' || coalesce(cond, '') || ']', ', '
        ORDER BY c::regclass::text), '') FROM pg_extension e, unnest(e.extconfig, e.extcondition) AS u(c, cond)
        WHERE e.extname = 'pg_cubelet'" >> "$out"
    psql_db "$db" -c "SELECT 'comment: ' || obj_description(oid, 'pg_extension') FROM pg_extension WHERE extname = 'pg_cubelet'" >> "$out"
}

assert_same_catalog() {
    psql_db postgres -c "CREATE DATABASE $FRESH_DB" >/dev/null
    psql_db "$FRESH_DB" -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_cubelet" >/dev/null
    dump_catalog "$FRESH_DB" "$WORK/catalog-fresh.txt"
    dump_catalog "$DRILL_DB" "$WORK/catalog-upgraded.txt"
    [ "$(grep -c '^== ' "$WORK/catalog-fresh.txt")" -gt 20 ] || fail "the extension dump of the fresh database is implausibly small"
    diff -u "$WORK/catalog-fresh.txt" "$WORK/catalog-upgraded.txt" > "$WORK/catalog.diff" \
        || { head -n 80 "$WORK/catalog.diff" >&2; fail "the upgraded catalog differs from a fresh install of $HEAD_VERSION (full diff: $WORK/catalog.diff)"; }
    pass "the upgraded catalog equals a fresh install of $HEAD_VERSION ($(grep -c '^== ' "$WORK/catalog-fresh.txt") extension objects, pg_dump --schema-only normalized, extconfig and comment)"
}

assert_worker_version() {
    local compiled installed idle
    IFS='|' read -r compiled installed idle <<< "$(scalar "SELECT compiled, installed, idle FROM cubelet.worker_version()")"
    [ "$compiled|$installed|$idle" = "$1|$2|$3" ] \
        || fail "worker_version() is $compiled|$installed|idle=$idle, expected $1|$2|idle=$3"
    pass "worker_version(): compiled $compiled, installed $installed, idle $idle"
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
    out="$(sql -c "VACUUM fx.t_nat" -c "VACUUM fx.t_dflt" -c "SELECT * FROM cubelet.maintenance_status()" 2>&1)" \
        || fail "$label: VACUUM or maintenance_status() failed: $out"
    ! grep -q '^WARNING:' <<< "$out" || fail "$label: a native index drew a WARNING: $out"
    [ "$(index_files)" = "$INDEX_FILES_BEFORE" ] || fail "$label: an index the base built was rebuilt: $INDEX_FILES_BEFORE -> $(index_files)"
    pass "$label: the native indexes $BASE_VERSION built stay readable (format 3, same word, calibration and relfilenode; VACUUM is quiet)"
}

# After the update: create_index builds native, and the native indexes take inserts.
assert_after_update() {
    sql -c "CREATE TABLE fx.t_new (id bigint PRIMARY KEY, embedding vector(8))" -c "INSERT INTO fx.t_new SELECT * FROM fx.t_dflt" \
        -c "SELECT cubelet.create_index('fx.t_new', 'embedding', 'l2')" >/dev/null
    [ "$(index_ams fx.t_new)" = cubelet ] || fail "create_index built '$(index_ams fx.t_new)' on fx.t_new, not a native index"
    [ "$(format_word fx.t_new_embedding_cubelet_idx)" = "$HEAD_FORMAT_WORD" ] || fail "a new native index does not store format word $HEAD_FORMAT_WORD"
    sql -c "INSERT INTO fx.t_nat SELECT 2000 + g, g % 4, '[8,7,6,5,4,3,2,1]'::vector FROM generate_series(1, 20) g" >/dev/null
    [ "$(PGOPTIONS='-c enable_seqscan=off' scalar "SELECT count(*) FROM (SELECT id FROM fx.t_nat WHERE tenant_id = 2
        ORDER BY embedding <=> '[8,7,6,5,4,3,2,1]' LIMIT 5) q WHERE id > 2000")" = 5 ] \
        || fail "the native index does not return the rows inserted after the update"
    [ "$(scalar "SELECT count(*) FROM cubelet.doctor() WHERE status = 'fail'")" = 0 ] \
        || fail "cubelet.doctor() fails after the update: $(scalar "SELECT string_agg(check_name || ': ' || detail, '; ') FROM cubelet.doctor() WHERE status = 'fail'")"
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
    lib="$(find_one "$HEAD_PKG" 'pg_cubelet shared library' \( -name pg_cubelet.so -o -name pg_cubelet.dylib \))"
    control="$(find_one "$HEAD_PKG" 'pg_cubelet.control' -name pg_cubelet.control)"
    put 755 "$lib" "$PKGLIBDIR"
    put 644 "$control" "$EXTDIR"
    while read -r script; do
        put 644 "$script" "$EXTDIR"
    done < <(find "$HEAD_PKG" -type f -name 'pg_cubelet--*.sql')
    for script in "$REPO_ROOT"/pg_cubelet/sql/pg_cubelet--*--*.sql; do
        [ -f "$EXTDIR/${script##*/}" ] || fail "cargo pgrx package did not carry ${script##*/}"
    done
    [ -f "$EXTDIR/pg_cubelet--$HEAD_VERSION.sql" ] || fail "cargo pgrx package did not write pg_cubelet--$HEAD_VERSION.sql"
}

step "pg_cubelet $BASE_VERSION (release $ASSET) on $PG_VERSION"
fetch_base
build_head
install_base
init_cluster
start_pg
psql_db postgres -c "CREATE DATABASE $DRILL_DB" >/dev/null
load_fixture
[ "$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_cubelet'")" = "$BASE_VERSION" ] \
    || fail "the fixture database is not at $BASE_VERSION"
assert_worker_version "$BASE_VERSION" "$BASE_VERSION" f
[ "$(index_ams fx.t_dflt)" = cubelet ] || fail "the base's create_index built '$(index_ams fx.t_dflt)' on fx.t_dflt, not a native index"
for index in $NATIVE_INDEXES; do
    # An older format must stay readable and writable (contributing.md): the format change adds that check here.
    [ "$(format_word "$index")" = "$HEAD_FORMAT_WORD" ] \
        || fail "$index, built by $BASE_VERSION, stores format word $(format_word "$index"), not this tree's $HEAD_FORMAT_WORD: the drill has no check yet that an older format stays readable and writable"
    [ "$(layout_tag "$index")" = "$HEAD_LAYOUT_TAG" ] \
        || fail "$index, built by $BASE_VERSION, has metapage layout tag $(layout_tag "$index"), not this tree's $HEAD_LAYOUT_TAG: the drill has no branch for an older layout"
done
[ "$(scalar "SELECT calib_samples >= 50 AND nprobe = calib_nprobe AND pool = calib_pool FROM cubelet.index_calibration('fx.t_nat_idx')")" = t ] \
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
fi
sql -c "ALTER EXTENSION pg_cubelet UPDATE" >/dev/null 2> "$WORK/update.stderr" \
    || { cat "$WORK/update.stderr" >&2; fail "ALTER EXTENSION pg_cubelet UPDATE failed in $ORDER order (update-first cannot create C functions the old library lacks)"; }
[ "$(scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_cubelet'")" = "$HEAD_VERSION" ] \
    || fail "ALTER EXTENSION pg_cubelet UPDATE did not reach $HEAD_VERSION"
! grep -q '^WARNING:' "$WORK/update.stderr" || { cat "$WORK/update.stderr" >&2; fail "the update warned"; }
pass "ALTER EXTENSION pg_cubelet UPDATE: $BASE_VERSION -> $HEAD_VERSION, no warning"
if [ "$ORDER" = update-first ]; then
    assert_worker_version "$BASE_VERSION" "$HEAD_VERSION" t
    restart_pg
fi
assert_worker_version "$HEAD_VERSION" "$HEAD_VERSION" f
snapshot after
assert_same_snapshot after
assert_same_catalog
assert_native_current "after the update"
[ "$(scalar "SELECT count(*) FROM cubelet.reindex_native_indexes(true)")" = 0 ] \
    || fail "reindex_native_indexes(dry_run => true) lists an index although every native index is at this tree's format"
assert_after_update

pass "in-place upgrade $BASE_TAG -> $HEAD_VERSION ($ORDER) on $PG_VERSION, ${SECONDS}s"
