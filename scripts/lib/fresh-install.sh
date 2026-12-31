# shellcheck shell=bash
# The checks a fresh install of pg_cubelet passes, sourced by release-smoke.sh, docker-smoke.sh and
# install-drill.sh. The caller defines sql (its psql with ON_ERROR_STOP, at the database to check;
# arguments pass through) and fail <message> (says FAIL and exits).

fresh_scalar() { sql -tAc "$1"; }

# <version>: CREATE EXTENSION pg_cubelet installs at exactly <version>, and the library loaded was compiled
# as <version> (extversion is the control file's and the SQL's: a stale library would pass on it alone).
# pgvector first: CREATE EXTENSION pg_cubelet installs its opclasses only if vector is already there (else an
# event trigger does, later).
check_create_extension() {
    local installed library
    sql -c "CREATE EXTENSION IF NOT EXISTS vector"
    sql -c "CREATE EXTENSION pg_cubelet"
    installed="$(fresh_scalar "SELECT extversion FROM pg_extension WHERE extname = 'pg_cubelet'")"
    [ "$installed" = "$1" ] || fail "CREATE EXTENSION installed '$installed', expected '$1'"
    library="$(fresh_scalar "SELECT compiled || '|' || idle::text FROM cubelet.worker_version()")"
    [ "$library" = "$1|false" ] \
        || fail "the library is '$library' (compiled|idle), expected '$1|false': not the build of this version"
    echo "PASS: CREATE EXTENSION pg_cubelet installed at $installed, by the library compiled as $1" >&2
}

# The core schema objects exist and cubelet.doctor() reports no failure.
check_schema() {
    local doctor_fail
    [ "$(fresh_scalar "SELECT to_regclass('cubelet.index_maintenance') IS NOT NULL")" = "t" ] \
        || fail "cubelet.index_maintenance missing after a fresh install"
    doctor_fail="$(fresh_scalar "SELECT coalesce(string_agg(check_name || ': ' || detail, '; '), '') FROM cubelet.doctor() WHERE status = 'fail'")"
    [ -z "$doctor_fail" ] || fail "cubelet.doctor() reports a failure: $doctor_fail"
    echo "PASS: core schema objects present, cubelet.doctor() reports no failure" >&2
}

# <table>: cubelet.create_index builds a native index on 50 rows of a new <table>, and the planner's
# scan of it returns the nearest row. <table> stays, with its index.
check_native_scan() {
    local table="$1" query plan id
    # Unquoted into SQL and the index name: only a bare lower-case identifier is safe.
    [[ $table =~ ^[a-z_][a-z0-9_]*$ ]] || fail "check_native_scan: '$table' is not a bare lower-case identifier"
    sql -c "CREATE TABLE $table (id bigint PRIMARY KEY, embedding vector(3))"
    sql -c "INSERT INTO $table SELECT g, ('[' || g || ',1,0]')::vector FROM generate_series(1, 50) g"
    sql -c "SELECT cubelet.create_index('$table', 'embedding')" >/dev/null
    query="SELECT id FROM $table ORDER BY embedding <=> '[50,1,0]' LIMIT 1"
    plan="$(PGOPTIONS='-c enable_seqscan=off' fresh_scalar "EXPLAIN (COSTS OFF) $query")"
    case "$plan" in
        *"${table}_embedding_cubelet_idx"*) ;;
        *) fail "the planner did not use the pg_cubelet index: $plan" ;;
    esac
    id="$(PGOPTIONS='-c enable_seqscan=off' fresh_scalar "$query")"
    [ "$id" = "50" ] || fail "native index scan returned '$id', expected the nearest row '50'"
    echo "PASS: native index (access method) scan returned the nearest row" >&2
}

# DROP EXTENSION pg_cubelet removes the extension and its schema.
check_drop_extension() {
    sql -c "DROP EXTENSION pg_cubelet"
    [ "$(fresh_scalar "SELECT count(*) FROM pg_extension WHERE extname = 'pg_cubelet'")" = "0" ] \
        || fail "DROP EXTENSION pg_cubelet left the extension registered"
    [ "$(fresh_scalar "SELECT to_regnamespace('cubelet') IS NULL")" = "t" ] \
        || fail "DROP EXTENSION pg_cubelet left the pg_cubelet schema behind"
    echo "PASS: DROP EXTENSION pg_cubelet removed the extension and its schema" >&2
}
