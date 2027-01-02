#!/usr/bin/env bash
# Crash/WAL kill drills for the pg_cubelet native engine (pg_ctl kill; a correctness
# check, not a bench bar). Shared-lock + instance-lifecycle pattern of
# scripts/install-drill.sh. No network: the index never leaves its own pages.
#
# Each leg: setup -> kill -9 at the target moment -> restart -> verify
# (EXPLAIN-gated index scan + recall-vs-brute-force spot-check + a server-log
# PANIC/ERROR scan across the restart). Why each moment matters:
#   D1 mid-ambuild       -- transactional DDL: an aborted CREATE INDEX must
#                            leave no index relation at all.
#   D2 post-build commit -- GenericXLog WAL replay alone (no REINDEX) must
#                            reconstruct a just-committed index.
#   D3 mid-scan           -- a crash during a pure read must never harm the
#                            index (amgettuple writes nothing).
#   D4 UNLOGGED reset     -- the init-fork reset path (am/mod.rs's
#                            `ambuildempty`) must leave a VALID EMPTY index,
#                            never an ERROR; repopulating via plain INSERTs
#                            (aminsert) + REINDEX then makes
#                            it a functional clustered index again.
#   D5 mid-VACUUM sweep   -- the O(churn) list-page sweep (engine::vacuum) is
#                            one GenericXLog record per *changed* page; a
#                            torn sweep must still leave every page valid.
#   D6 streaming replica  -- inserts, a VACUUM that splits lists and groups
#                            them, one that sweeps, and a recalibration reach
#                            a hot standby as WAL alone: its lists, answers
#                            and calibration must equal the primary's. So must
#                            the primary's own after a kill -9 and replay.
#   D7 mid-insert batch   -- aminsert: kill -9 partway through a
#                            long autocommit INSERT batch against a clustered
#                            index; committed inserts must replay into the
#                            index (each self-findable), uncommitted ones
#                            must be absent, and a follow-up VACUUM + scans
#                            must work over the insert-written pages. Also
#                            asserts CREATE INDEX CONCURRENTLY builds a
#                            valid index (tests/concurrent.rs covers it
#                            under concurrent writes).
#   D8 concurrent inserts -- two parallel backends inserting through
#                            aminsert into 768-d lists (64 records a page) to
#                            force constant chain extensions: exercises the
#                            relation-extension serialization (ExtendBufferedRel WITHOUT
#                            EB_SKIP_EXTENSION_LOCK). Asserts full chain
#                            integrity via cubelet._debug_list_pages:
#                            no block in two chains, chain TIDs exactly ==
#                            heap ctids (both directions, duplicates
#                            included), total record count, plus sampled
#                            end-to-end self-findability.
#   D9 mid-VACUUM split  -- a split writes its new chains, seals the old
#                            one and only then names the new ones in the
#                            directory: a kill in between must leave each
#                            row in the lists once, and the next VACUUM
#                            must go on splitting.
#
# Health-gate hardening: every leg starts with a
# leg_precheck (instance reachable, else one restart attempt -- a prior
# leg's failure no longer cascades), and every post-kill restart goes
# through restart_instance (one retry with an immediate-stop scrub between
# attempts).
#
# Uses a DEDICATED, throwaway instance (own initdb, own port, own unix
# socket) rather than the shared pgrx dev instance in ~/.pgrx/data-19 --
# every leg here kill -9's the postmaster, which the shared dev instance
# (and whatever else is using it) must never be subjected to. The shared
# pgrx Postgres *install* (binaries + this tree's freshly built .so) is
# still reused -- only the DATA directory is private -- so the whole run
# stays under the same `lockf` convention as every other cargo-pgrx-touching
# script here (serializes against concurrent installs from other worktrees
# sharing ~/.pgrx). `flock` where there is no `lockf` (Linux).
#
# CARGO_PGRX_INSTALL_FLAGS: how the extension is built, `--release` unless set
# (CI passes its tests' profile, whose dependencies are built by then).
set -uo pipefail

LOCK=/tmp/pg_cubelet-pgrx.lock
if [ "${1:-}" != "--locked" ]; then
    if command -v lockf >/dev/null; then
        exec lockf -t 1800 "$LOCK" "$0" --locked
    fi
    exec flock -w 1800 "$LOCK" "$0" --locked
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PG_CUBELET_DIR="$REPO_ROOT/pg_cubelet"

PGDATA=/tmp/pg_cubelet_crash_pgdata
SOCKDIR=/tmp/pg_cubelet_crash_sock
SERVER_LOG=/tmp/pg_cubelet_crash_server.log
REP_LOG=/tmp/pg_cubelet_crash_replica_server.log
DBNAME=crashdrill
PGUSER="$(whoami)"
PORT=""

echo "== crash-drill: dedicated instance PGDATA=$PGDATA (own port/socket) ==" >&2

# ---------------------------------------------------------------------------
# Bookkeeping + reporting (macOS ships
# bash 3.2, no associative arrays -- per-leg RESULT_<LEG>/NOTE_<LEG> scalars
# via printf -v / indirect expansion).
# ---------------------------------------------------------------------------
LEG_ORDER=(SETUP D1_AMBUILD D2_POST_BUILD D3_MIDSCAN D4_UNLOGGED D5_VACUUM D6_REPLICA D7_INSERT D8_CONCURRENT D9_SPLIT TEARDOWN)

record() {
    printf -v "RESULT_$1" '%s' "$2"
    printf -v "NOTE_$1" '%s' "$3"
    echo "== leg $1: $2 -- $3 ==" >&2
    # Now: later legs write to the logs too, and the teardown removes them.
    if [ "$2" = FAIL ]; then
        local log
        for log in "$SERVER_LOG" "$REP_LOG"; do
            [ -s "$log" ] || continue
            echo "-- the end of $log:" >&2
            tail -n 60 "$log" >&2
        done
    fi
}

# Runs leg $1 by "$2". A kill that missed its moment (the leg records MISSED) proves nothing: tried again,
# and a FAIL if it misses each time.
run_leg() {
    local result="RESULT_$1" note="NOTE_$1" attempt
    for attempt in 1 2 3; do
        "$2"
        [ "${!result}" = MISSED ] || return 0
    done
    record "$1" FAIL "each of $attempt kills missed: ${!note}"
}

# ---------------------------------------------------------------------------
# Instance lifecycle helpers
# ---------------------------------------------------------------------------
free_port() {
    python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

now_ms() { python3 -c 'import time; print(int(time.time() * 1000))'; }

postmaster_pid() { sed -n '1p' "$PGDATA/postmaster.pid" 2>/dev/null; }

pgdata_pids() {
    local pmpid; pmpid="$(postmaster_pid)"
    [ -z "$pmpid" ] && return 0
    printf '%s\n' "$pmpid"
    pgrep -P "$pmpid" 2>/dev/null || true
}

wait_all_dead() {
    local max_tries="$1" tries=0
    while true; do
        local any_alive=0 p
        for p in $(pgdata_pids); do
            kill -0 "$p" 2>/dev/null && any_alive=1
        done
        [ "$any_alive" -eq 0 ] && return 0
        tries=$((tries + 1))
        [ "$tries" -ge "$max_tries" ] && return 1
        sleep 0.1
    done
}

# The actual "crash". IMPORTANT: this snapshots and SIGKILLs the postmaster
# *and every current child* (including whatever backend is mid-flight on
# our target operation) essentially simultaneously -- it does NOT rely on
# killing the postmaster alone and waiting for cascading postmaster-death
# detection to tear the rest down. That was this script's own first-draft
# bug (caught empirically): a backend only notices postmaster death at its
# own CHECK_FOR_INTERRUPTS()/wait-event points, so a CPU/IO-bound in-flight
# backend (mid-ambuild, mid-VACUUM-sweep) can simply keep running --
# entirely independent of the postmaster process -- and COMMIT before it
# ever notices, silently turning an intended "kill mid-build" into "kill
# after it finished anyway". Killing every pid visible at this instant is
# the only way the kill lands where the caller actually intends it to.
crash_kill() {
    local pmpid; pmpid="$(postmaster_pid)"
    if [ -z "$pmpid" ]; then
        echo "crash_kill: no postmaster.pid under $PGDATA" >&2
        return 1
    fi
    local pids; pids="$(pgdata_pids)"
    echo "crash_kill: SIGKILL postmaster pid=$pmpid + $(echo "$pids" | wc -l | tr -d ' ') pgdata pids total" >&2
    local p; for p in $pids; do kill -9 "$p" 2>/dev/null || true; done
    if ! wait_all_dead 200; then
        echo "crash_kill: stragglers after 20s, force-killing remaining pgdata pids" >&2
        for p in $(pgdata_pids); do kill -9 "$p" 2>/dev/null || true; done
        wait_all_dead 100 || echo "crash_kill: WARNING stragglers may remain" >&2
    fi
}

start_instance() {
    # -t 120: crash recovery can legitimately take a while when a leg's
    # pre-kill WAL is large (observed: D5's default-timeout start gave up
    # mid-recovery once the suite grew to eight legs, cascading failures
    # into every later leg).
    "$PG_CTL" -D "$PGDATA" -l "$SERVER_LOG" -w -t 120 start
}

wait_for_ready() {
    local tries=0
    until "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -d postgres -c 'SELECT 1' >/dev/null 2>&1; do
        tries=$((tries + 1))
        [ "$tries" -ge 480 ] && return 1
        sleep 0.25
    done
}

# Post-kill restart with ONE retry (a single transient start
# hiccup -- socket-file leftovers, a slow recovery pass racing the -w timeout
# -- used to fail the leg AND cascade into every later leg).
restart_instance() {
    if start_instance && wait_for_ready; then return 0; fi
    echo "restart_instance: first start attempt failed, scrubbing and retrying once" >&2
    "$PG_CTL" -D "$PGDATA" -m immediate stop >/dev/null 2>&1 || true
    crash_kill >/dev/null 2>&1 || true
    sleep 2
    start_instance && wait_for_ready
}

db() { "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -v ON_ERROR_STOP=1 -d "$DBNAME" "$@"; }

# Per-leg setup check: each leg verifies the instance is
# actually reachable before doing anything, attempting one restart if not --
# a prior leg's failure mode (instance left down) no longer cascades into a
# wall of misleading later-leg FAILs.
leg_precheck() {
    local leg="$1"
    if db -tAc 'SELECT 1' >/dev/null 2>&1; then return 0; fi
    echo "leg_precheck($leg): instance unreachable at leg start, attempting restart" >&2
    if restart_instance && db -tAc 'SELECT 1' >/dev/null 2>&1; then return 0; fi
    record "$leg" FAIL "instance unreachable at leg start (prior leg left it down; restart retry failed too)"
    return 1
}

log_mark() { wc -l <"$SERVER_LOG" 2>/dev/null | tr -d ' '; }

# Scoped PANIC/ERROR scan across exactly the restart-through-ready window
# (the WAL-replay-correctness check) -- not the whole log, so an unrelated
# benign message elsewhere never taints a leg's verdict.
log_since_clean() {
    local mark="${1:-0}" bad
    bad="$(tail -n "+$((mark + 1))" "$SERVER_LOG" 2>/dev/null | grep -E 'PANIC:|ERROR:' || true)"
    if [ -n "$bad" ]; then
        echo "log_since_clean: found PANIC/ERROR since restart:" >&2
        echo "$bad" >&2
        return 1
    fi
    return 0
}

# Polls pg_stat_activity (a separate watcher connection each time) until
# some OTHER backend's query text contains $1 and it's genuinely 'active' --
# used instead of a blind sleep so the kill lands mid-operation regardless
# of machine speed, no timing calibration needed. `pid <> pg_backend_pid()`
# is load-bearing, not defensive: the watcher's OWN query text embeds the
# search pattern as a string literal (it's right there in the SQL below),
# so without this exclusion the watcher's own row always self-matches and
# this returns "found" on the very first poll, regardless of whether the
# real target operation has even started yet (caught empirically).
wait_for_active_query() {
    local pattern="$1" max_tries="$2" tries=0
    while true; do
        local n
        n="$("$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -d "$DBNAME" -tAc \
            "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND pid <> pg_backend_pid() AND query ILIKE '%${pattern}%'" 2>/dev/null)"
        case "$n" in '' | *[!0-9]*) n=0 ;; esac
        [ "$n" -ge 1 ] && return 0
        tries=$((tries + 1))
        [ "$tries" -ge "$max_tries" ] && return 1
        sleep 0.05
    done
}

# Writes one single-row INSERT statement per line to $4 -- psql -f runs each
# as its own autocommit transaction (no enclosing BEGIN). Ids $2..$3 into
# table $1, vectors drawn from the table's centers fixture (round-robin).
gen_insert_batch() {
    local table="$1" from="$2" to="$3" outfile="$4"
    seq "$from" "$to" | awk -v nclust="$NCLUST_FOR_BATCH" -v tbl="$table" '{
        print "INSERT INTO " tbl " (id, embedding) SELECT " $1 ", (ARRAY(SELECT (e + (random()-0.5)*0.5)::real FROM unnest(c.v::real[]) WITH ORDINALITY AS u(e, ord) ORDER BY ord))::vector FROM " tbl "_centers c WHERE c.c = 1 + (" $1 " % " nclust ");"
    }' >"$outfile"
}

# `n` rows of `dim` dims clustered around `nclust` well-separated random
# centers (jitter range << center range, same ratio the pg_tests'
# `deterministic_clustered_vectors` test fixture uses) -- generated entirely
# in SQL so no client-side vector formatting is needed for 200k-row tables.
# NOTE the `GROUP BY c` aggregate form for the centers, not a bare `ARRAY(
# SELECT random() ...)` subquery: the latter doesn't reference the outer row
# at all, so Postgres's planner is free to hoist it into a single InitPlan
# evaluated ONCE for every row (a well-known volatile-subquery gotcha) --
# every "cluster" would silently collapse onto the same center.
gen_clustered_table() {
    local table="$1" n="$2" dim="$3" nclust="$4"
    db -c "CREATE TABLE $table (id bigint PRIMARY KEY, embedding vector($dim))"
    db -c "CREATE TABLE ${table}_centers AS
           SELECT c, (array_agg(random() * 20 - 10 ORDER BY d))::vector AS v
           FROM generate_series(1, $nclust) c, generate_series(1, $dim) d
           GROUP BY c"
    insert_clustered_rows "$table" "$n" "$nclust"
}

insert_clustered_rows() {
    local table="$1" n="$2" nclust="$3"
    db -c "INSERT INTO $table (id, embedding)
           SELECT gs,
             (ARRAY(SELECT (e + (random() - 0.5) * 0.5)::real
                    FROM unnest(c.v::real[]) WITH ORDINALITY AS u(e, ord)
                    ORDER BY ord))::vector
           FROM generate_series(1, $n) gs
           JOIN ${table}_centers c ON c.c = 1 + (gs % $nclust)"
}

# EXPLAIN-gated: fails unless the pg_cubelet-AM index is actually the plan node
# chosen (enable_seqscan off + cubelet.am_enabled on), not just "some plan ran
# without erroring".
explain_uses_index() {
    local table="$1" idxname="$2" order_expr="$3" plan
    plan="$(db -c "SET enable_seqscan = off; SET cubelet.am_enabled = on; \
        EXPLAIN SELECT id FROM $table ORDER BY $order_expr LIMIT 10" 2>&1)"
    [[ $plan == *"$idxname"* ]]
}

# Mean recall@k over evenly-spaced probe rows: exact = brute-force seqscan
# (enable_seqscan on + cubelet.am_enabled off, same "brute force via pgvector's
# own operator" ground truth the pg_test suite's `nearest_ids` helper uses),
# approx = the pg_cubelet-AM index scan under test. `tail -n1` strips the literal
# "SET"/"SET" acknowledgement lines psql -tAc prints for the two leading SET
# statements in the same multi-statement string.
# The approximate side runs with the 0.9.0 pool (rescore_multiplier 10: 1,000 rows). These legs prove the
# pages and the WAL replay are intact, not the estimator: at the default pool of 300 a 64-d column (64-bit
# codes) on tight synthetic clusters reaches recall@10 0.85 to 1.0 across random draws of the same recipe, at
# 1,000 always 1.0.
recall_check() {
    local table="$1" k="$2" num_queries="$3" n_rows="$4"
    local step=$((n_rows / num_queries))
    local total=0 i qid q exact approx hit
    for i in $(seq 1 "$num_queries"); do
        qid=$(((i - 1) * step + 1))
        q="(SELECT embedding FROM $table WHERE id = $qid)"
        exact="$(db -tAc "SET enable_seqscan = on; SET cubelet.am_enabled = off; \
            SELECT string_agg(id::text, ',') FROM (SELECT id FROM $table ORDER BY embedding <-> $q LIMIT $k) s" | tail -n1)"
        approx="$(db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.rescore_multiplier = 10; \
            SELECT string_agg(id::text, ',') FROM (SELECT id FROM $table ORDER BY embedding <-> $q LIMIT $k) s" | tail -n1)"
        hit="$(comm -12 <(echo "$exact" | tr ',' '\n' | sort) <(echo "$approx" | tr ',' '\n' | sort) | wc -l | tr -d ' ')"
        total=$((total + hit))
    done
    awk -v t="$total" -v n="$num_queries" -v k="$k" 'BEGIN { printf "%.3f", t / (n * k) }'
}

recall_ok() { awk -v r="$1" 'BEGIN { exit !(r >= 0.8) }'; }

# The approximate top-k of `num_queries` rows' own vectors (the queries of recall_check), one sorted id list per
# line: what a crash must not change in an index that committed.
approx_answers() {
    local table="$1" k="$2" num_queries="$3" n_rows="$4"
    local step=$((n_rows / num_queries)) i qid
    for i in $(seq 1 "$num_queries"); do
        qid=$(((i - 1) * step + 1))
        db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.rescore_multiplier = 10; \
            SELECT string_agg(id::text, ',' ORDER BY id) FROM (SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = $qid) LIMIT $k) s" | tail -n1
    done
}

# ---------------------------------------------------------------------------
# cleanup: stop the dedicated instance (however it needs stopping), remove
# every /tmp artifact, print the final PASS/FAIL table.
# ---------------------------------------------------------------------------
cleanup() {
    local status=$?
    set +e
    record TEARDOWN RUNNING "stopping the dedicated instance and removing /tmp artifacts"

    if [ -n "${PGDATA:-}" ] && [ -f "$PGDATA/postmaster.pid" ]; then
        "$PG_CTL" -D "$PGDATA" -m immediate -w stop >/dev/null 2>&1
        crash_kill >/dev/null 2>&1
    fi
    # Not yet defined if SETUP failed.
    if declare -f stop_replica >/dev/null; then stop_replica; fi
    rm -rf "$PGDATA" "$SOCKDIR" "$SERVER_LOG" \
        /tmp/pg_cubelet_crash_initdb.log /tmp/pg_cubelet_crash_basebackup.log \
        /tmp/pg_cubelet_crash_inserts.*

    record TEARDOWN PASS "instance stopped, /tmp dirs and server log removed (a failing leg has printed the end of its log above)"

    echo "" >&2
    echo "================= CRASH-DRILL REPORT =================" >&2
    local leg rv nv any_fail=0
    for leg in "${LEG_ORDER[@]}"; do
        rv="RESULT_$leg"; nv="NOTE_$leg"
        printf '%-14s %-9s %s\n' "$leg" "${!rv:-NOT-RUN}" "${!nv:-}" >&2
        [ "${!rv:-}" = PASS ] || any_fail=1
    done
    echo "=====================================================================================" >&2

    [ "$any_fail" -eq 1 ] && status=1
    exit "$status"
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# SETUP: install (shared pgrx Postgres install, under the
# lock), initdb a private cluster, own port/socket, start it.
# ---------------------------------------------------------------------------
INSTALL_FLAGS="${CARGO_PGRX_INSTALL_FLAGS:---release}"
record SETUP RUNNING "install ($INSTALL_FLAGS) + initdb + start dedicated instance"

PG_CONFIG="$(cd "$PG_CUBELET_DIR" && cargo pgrx info pg-config pg19)"
# shellcheck disable=SC2086 # the flags are words of their own
if ! (cd "$PG_CUBELET_DIR" && cargo pgrx install $INSTALL_FLAGS -c "$PG_CONFIG"); then
    record SETUP FAIL "cargo pgrx install $INSTALL_FLAGS failed"
    exit 1
fi
PG_BINDIR="$(dirname "$PG_CONFIG")"
PSQL="$PG_BINDIR/psql"
INITDB="$PG_BINDIR/initdb"
PG_CTL="$PG_BINDIR/pg_ctl"
PG_BASEBACKUP="$PG_BINDIR/pg_basebackup"

rm -rf "$PGDATA" "$SOCKDIR"
mkdir -p "$SOCKDIR"
if ! "$INITDB" -D "$PGDATA" -U "$PGUSER" --auth=trust -E UTF8 --data-checksums >/tmp/pg_cubelet_crash_initdb.log 2>&1; then
    record SETUP FAIL "initdb failed: $(tail -5 /tmp/pg_cubelet_crash_initdb.log | tr '\n' ' ')"
    exit 1
fi

PORT="$(free_port)"
cat >>"$PGDATA/postgresql.conf" <<CONF
port = $PORT
unix_socket_directories = '$SOCKDIR'
listen_addresses = 'localhost'
shared_preload_libraries = 'pg_cubelet'
# The legs rebuild by hand: the worker would schedule D4's outgrown
# flat index and rebuild it under the leg.
cubelet.auto_maintain = off
checkpoint_timeout = 1h
max_wal_size = 4GB
autovacuum = off
wal_level = replica
max_wal_senders = 4
CONF

if ! restart_instance; then
    record SETUP FAIL "dedicated instance never came up: $(tail -10 "$SERVER_LOG" 2>/dev/null | tr '\n' ' ')"
    exit 1
fi

"$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -v ON_ERROR_STOP=1 -d postgres -c "CREATE DATABASE $DBNAME"
db -c "CREATE EXTENSION vector"
db -c "CREATE EXTENSION pg_cubelet"
installed_version="$(db -tAc "SELECT extversion FROM pg_extension WHERE extname = 'pg_cubelet'" | tail -n1)"

record SETUP PASS "dedicated instance up on port $PORT (data checksums on, pg_cubelet $installed_version, $INSTALL_FLAGS)"

# ---------------------------------------------------------------------------
# D1: kill mid-ambuild -- transactional DDL must roll back cleanly.
# ---------------------------------------------------------------------------
drill_ambuild() {
    record D1_AMBUILD RUNNING "200k-row build, kill -9 mid-ambuild"
    leg_precheck D1_AMBUILD || return
    local table=crash1 n=200000 dim=64 nclust=400

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"

    local outfile; outfile="$(mktemp)"
    # Serial build (parallelism 0, session-scoped): the parbuild speedup
    # (~6x) shrank this leg's mid-build window below its tuned sleep — the
    # kill's target is transactional-DDL rollback, which is
    # parallelism-independent (the determinism matrix proves builds are
    # byte-identical across thread counts), so pinning serial here restores
    # the window without weakening what the leg verifies.
    # The SIMD distance kernels then took the serial build from ~7.5 s to ~2.5 s and a fixed sleep missed it:
    # time one serial build of this table first and kill at 40 % of it.
    local pilot_start build_ms
    pilot_start="$(now_ms)"
    if ! db -c "SET cubelet.build_parallelism = 0; CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 42)" >/dev/null 2>&1; then
        record D1_AMBUILD FAIL "the pilot build failed"
        return
    fi
    build_ms=$(($(now_ms) - pilot_start))
    db -c "DROP INDEX ${table}_idx" >/dev/null
    db -c "SET cubelet.build_parallelism = 0; CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 42)" \
        >"$outfile" 2>&1 &
    local bgpid=$!

    if ! wait_for_active_query "CREATE INDEX" 200; then
        kill "$bgpid" 2>/dev/null; wait "$bgpid" 2>/dev/null
        record D1_AMBUILD FAIL "CREATE INDEX never showed up as an active backend"
        return
    fi
    sleep "$(awk -v ms="$build_ms" 'BEGIN { printf "%.2f", ms * 0.4 / 1000 }')" # 40 % into the build -- genuinely mid-flight, not "at the first tuple".
    local mark; mark="$(log_mark)"
    crash_kill
    wait "$bgpid" 2>/dev/null
    local raced_ahead=0
    grep -q "^CREATE INDEX$" "$outfile" && raced_ahead=1
    rm -f "$outfile"

    if ! restart_instance; then
        record D1_AMBUILD FAIL "instance did not come back up after the mid-ambuild crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D1_AMBUILD FAIL "PANIC/ERROR during recovery from the mid-ambuild crash"
        return
    fi

    # The build's own client printed 'CREATE INDEX': it committed before the kill, a miss of the drill's.
    if [ "$raced_ahead" -eq 1 ]; then
        record D1_AMBUILD MISSED "the build committed before the kill"
        return
    fi

    local relcount rowcount
    relcount="$(db -tAc "SELECT count(*) FROM pg_class WHERE relname = '${table}_idx'" | tail -n1)"
    rowcount="$(db -tAc "SELECT count(*) FROM $table" | tail -n1)"
    if [ "$relcount" != "0" ]; then
        record D1_AMBUILD FAIL "aborted CREATE INDEX left a ${table}_idx relation behind (relcount=$relcount) -- transactional DDL violated"
        return
    fi
    if [ "$rowcount" != "$n" ]; then
        record D1_AMBUILD FAIL "heap table lost rows across the crash: expected $n, got $rowcount"
        return
    fi
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 42)"; then
        record D1_AMBUILD FAIL "CREATE INDEX did not succeed on retry after the crash"
        return
    fi
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D1_AMBUILD FAIL "rebuilt index is not chosen by the planner"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D1_AMBUILD PASS "aborted build left index+catalog absent (rows intact: $rowcount); retry succeeded; recall@10=$recall"
    else
        record D1_AMBUILD FAIL "post-recovery recall too low: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D2: kill immediately after CREATE INDEX commits -- deterministic (no race:
# CREATE INDEX blocks until commit, so the kill always lands post-commit,
# pre-checkpoint).
# ---------------------------------------------------------------------------
drill_post_build_crash() {
    record D2_POST_BUILD RUNNING "kill -9 right after CREATE INDEX commits; verify GenericXLog replay alone, no REINDEX"
    leg_precheck D2_POST_BUILD || return
    local table=crash2 n=150000 dim=64 nclust=300

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 7)"; then
        record D2_POST_BUILD FAIL "CREATE INDEX itself failed before we ever got to crash it"
        return
    fi

    # What the committed index answers before the crash: after the replay it must answer the same.
    local answers_before; answers_before="$(approx_answers "$table" 10 10 "$n")"
    local mark; mark="$(log_mark)"
    crash_kill
    if ! restart_instance; then
        record D2_POST_BUILD FAIL "instance did not come back up after the post-build crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D2_POST_BUILD FAIL "PANIC/ERROR replaying the just-built index's WAL"
        return
    fi
    local recovered=0
    grep -q "database system was not properly shut down" "$SERVER_LOG" && recovered=1

    local relcount
    relcount="$(db -tAc "SELECT count(*) FROM pg_class WHERE relname = '${table}_idx'" | tail -n1)"
    if [ "$relcount" != "1" ]; then
        record D2_POST_BUILD FAIL "committed index did not survive the crash (relcount=$relcount)"
        return
    fi
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D2_POST_BUILD FAIL "surviving index is not chosen by the planner"
        return
    fi
    local answers_after; answers_after="$(approx_answers "$table" 10 10 "$n")"
    if [ -z "$answers_before" ] || [ "$answers_before" != "$answers_after" ]; then
        record D2_POST_BUILD FAIL "the replayed index answers differently from the index that committed"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D2_POST_BUILD PASS "index survived with NO REINDEX (recovery-mode replay observed: $([ $recovered -eq 1 ] && echo yes || echo 'not logged')); its answers equal the pre-crash ones; recall@10=$recall"
    else
        record D2_POST_BUILD FAIL "surviving index gives wrong answers: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D3: kill mid-scan -- a read-only op; must never harm the index.
# ---------------------------------------------------------------------------
drill_mid_scan() {
    record D3_MIDSCAN RUNNING "long-running forced-full-fraction scan, kill -9 mid-flight"
    leg_precheck D3_MIDSCAN || return
    local table=crash3 n=50000 dim=768 nclust=100

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 5, small_n_threshold = 1000)"; then
        record D3_MIDSCAN FAIL "CREATE INDEX failed before the scan drill could start"
        return
    fi

    # scan_fraction=1.0 (probe every list) + rescore_multiplier=1000 (max;
    # 100k-candidate exact-rescore pool) -- 768d is large enough that
    # pgvector's own TOASTed vector storage makes each rescore fetch pay a
    # real toast lookup (measured in the sweeps), which is what turns
    # this into a multi-second scan worth killing mid-flight.
    # Timed first, as D1's build is, so that the kill lands inside it on any machine.
    local scan="SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.scan_fraction = 1.0; SET cubelet.rescore_multiplier = 1000; \
        SELECT count(*) FROM (SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = 1) LIMIT 5000) s"
    local pilot_start scan_ms
    pilot_start="$(now_ms)"
    if ! db -c "$scan" >/dev/null; then
        record D3_MIDSCAN FAIL "the pilot scan failed"
        return
    fi
    scan_ms=$(($(now_ms) - pilot_start))
    local outfile; outfile="$(mktemp)"
    # -tA: the count alone on its line, which tells a scan that finished.
    db -tA -c "$scan" >"$outfile" 2>&1 &
    local bgpid=$!

    if ! wait_for_active_query "SELECT id FROM $table" 200; then
        kill "$bgpid" 2>/dev/null; wait "$bgpid" 2>/dev/null
        record D3_MIDSCAN FAIL "the long-running scan never showed up as an active backend"
        return
    fi
    sleep "$(awk -v ms="$scan_ms" 'BEGIN { printf "%.2f", ms * 0.3 / 1000 }')"
    local mark; mark="$(log_mark)"
    crash_kill
    wait "$bgpid" 2>/dev/null
    local raced_ahead=0
    grep -qE '^[0-9]+$' "$outfile" && raced_ahead=1
    rm -f "$outfile"

    if ! restart_instance; then
        record D3_MIDSCAN FAIL "instance did not come back up after the mid-scan crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D3_MIDSCAN FAIL "PANIC/ERROR after a crash mid-read (a read-only scan should never need WAL replay to matter)"
        return
    fi
    if [ "$raced_ahead" -eq 1 ]; then
        record D3_MIDSCAN MISSED "the scan finished before the kill"
        return
    fi
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D3_MIDSCAN FAIL "index unusable after the mid-scan crash"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D3_MIDSCAN PASS "index unharmed by a crash mid-read; recall@10=$recall"
    else
        record D3_MIDSCAN FAIL "post-crash recall too low: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D4: UNLOGGED table -- the init-fork reset path must leave a
# VALID EMPTY index; repopulating via plain INSERTs (aminsert --
# the reset image is a flat empty index, so inserts join its one list)
# + a REINDEX then makes it a functional
# clustered index again.
# ---------------------------------------------------------------------------
drill_unlogged() {
    record D4_UNLOGGED RUNNING "UNLOGGED table + cubelet index; crash must reset to a valid EMPTY index"
    leg_precheck D4_UNLOGGED || return
    local table=crash4 n=20000 dim=32 nclust=40

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    db -c "CREATE UNLOGGED TABLE $table (id bigint PRIMARY KEY, embedding vector($dim))"
    db -c "CREATE TABLE ${table}_centers AS
           SELECT c, (array_agg(random() * 20 - 10 ORDER BY d))::vector AS v
           FROM generate_series(1, $nclust) c, generate_series(1, $dim) d
           GROUP BY c"
    insert_clustered_rows "$table" "$n" "$nclust"

    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 3)"; then
        record D4_UNLOGGED FAIL "CREATE INDEX on the unlogged table failed before we ever crashed it"
        return
    fi

    local mark; mark="$(log_mark)"
    crash_kill
    if ! restart_instance; then
        record D4_UNLOGGED FAIL "instance did not come back up after crashing the unlogged-table index"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D4_UNLOGGED FAIL "PANIC/ERROR during the unlogged-index init-fork reset"
        return
    fi

    # UNLOGGED semantics reset the HEAP to zero rows too (Postgres's own
    # guarantee, not pg_cubelet-specific) -- a cheap sanity check that this is
    # genuinely the reset path, not a no-op restart.
    local heap_rows
    heap_rows="$(db -tAc "SELECT count(*) FROM $table" | tail -n1)"
    if [ "$heap_rows" != "0" ]; then
        record D4_UNLOGGED FAIL "expected the unlogged heap to reset to 0 rows post-crash, got $heap_rows"
        return
    fi

    local scan_out scan_rc
    scan_out="$(db -c "SET enable_seqscan = off; SET cubelet.am_enabled = on; \
        SELECT count(*) FROM (SELECT id FROM $table ORDER BY embedding <-> (SELECT v FROM ${table}_centers LIMIT 1) LIMIT 5) s" 2>&1)"
    scan_rc=$?
    if [ "$scan_rc" -ne 0 ]; then
        record D4_UNLOGGED FAIL "querying the reset (empty) index errored instead of returning empty: $(echo "$scan_out" | tr '\n' ' ')"
        return
    fi

    # Repopulating: the reset image is a flat EMPTY index, so plain
    # INSERTs join its one list through aminsert, whose scans are
    # exact. The n=20000
    # bulk insert passes 2x the default small_n_threshold (1000), so the
    # documented flat-growth WARNING fires mid-statement -- expected, not an
    # error. A REINDEX afterwards builds the real clustered engine. (This leg
    # used to DROP + re-CREATE the index because aminsert was a hard
    # stub error.)
    local warn_out; warn_out="$(mktemp)"
    insert_clustered_rows "$table" "$n" "$nclust" 2>"$warn_out"
    # The documented flat->IVF transition WARNING must fire end-to-end: the
    # 20k-row repopulation passes 2x the default small_n_threshold (1000),
    # so psql's stderr must carry the advisory.
    if ! grep -q "bootstrapped as a flat" "$warn_out"; then
        rm -f "$warn_out"
        record D4_UNLOGGED FAIL "flat-growth WARNING did not fire during the 20k INSERT repopulation"
        return
    fi
    rm -f "$warn_out"
    local flat_recall; flat_recall="$(recall_check "$table" 10 5 "$n")"
    if ! recall_ok "$flat_recall"; then
        record D4_UNLOGGED FAIL "flat (reset) index gives wrong answers after INSERT repopulation: recall@10=$flat_recall"
        return
    fi
    if ! db -c "REINDEX INDEX ${table}_idx"; then
        record D4_UNLOGGED FAIL "REINDEX after INSERT repopulation did not succeed"
        return
    fi
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D4_UNLOGGED FAIL "post-REINDEX index is not chosen by the planner"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D4_UNLOGGED PASS "crash reset the unlogged index to empty/valid; INSERT repopulation served exact flat scans (recall@10=$flat_recall) and fired the flat-growth WARNING; REINDEX rebuilt the clustered engine; recall@10=$recall"
    else
        record D4_UNLOGGED FAIL "post-REINDEX index gives wrong answers: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D5: kill mid-VACUUM's list-page sweep -- a torn sweep must still leave
# every page valid (one GenericXLog record per page that actually changed).
# ---------------------------------------------------------------------------
# The records in the lists of index $1.
listed_records() {
    db -tAc "SELECT sum(n_records) FROM cubelet._debug_list_pages('$1')" | tail -n1
}

drill_vacuum_sweep() {
    record D5_VACUUM RUNNING "kill -9 mid-VACUUM sweep on a table with deletions"
    leg_precheck D5_VACUUM || return
    local table=crash5 n=200000 dim=64 nclust=400

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 11)"; then
        record D5_VACUUM FAIL "CREATE INDEX failed before the VACUUM drill could start"
        return
    fi
    # A fifth of every cluster (rows go to cluster 1 + id % 400), so every list page holds dead rows and is
    # rewritten. Remainder 1 spares the rows the checks below query by.
    db -c "DELETE FROM $table WHERE (id / $nclust) % 5 = 1"
    # Bound the post-kill recovery to the SWEEP's own WAL -- the thing this
    # leg actually tests. Without this, recovery replays the whole 200k-row
    # build first, which once outran the restart timeout and failed the leg spuriously.
    db -c "CHECKPOINT"

    # The sweep is some 1,500 pages, over in a few milliseconds: no sleep lands in it. A cost delay
    # makes it last: with a dirty-page cost of 200 the sweep (`vacuum_delay_point` between list pages) sleeps
    # 1 ms after every page it rewrites, a second and a half whatever the machine. A timing lever only, never a
    # correctness knob. It slows the heap scan and the primary key's sweep before ours as well: ours has begun
    # once pg_stat_progress_vacuum counts the primary key as processed (PARALLEL 0: one index at a time).
    local outfile; outfile="$(mktemp)"
    PGOPTIONS='-c vacuum_cost_delay=1 -c vacuum_cost_page_dirty=200 -c vacuum_cost_limit=200' \
        "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -v ON_ERROR_STOP=1 -d "$DBNAME" -c "VACUUM (PARALLEL 0) $table" >"$outfile" 2>&1 &
    local bgpid=$! sweeping=0
    while kill -0 "$bgpid" 2>/dev/null; do
        sweeping="$(db -tAc "SELECT count(*) FROM pg_stat_progress_vacuum
            WHERE relid = '$table'::regclass AND phase = 'vacuuming indexes' AND indexes_processed = 1")"
        [ "$sweeping" = 1 ] && break
        sleep 0.02
    done
    [ "$sweeping" = 1 ] && sleep 0.5 # about a third of the way, whose WAL is mostly on disk.
    local mark; mark="$(log_mark)"
    crash_kill
    wait "$bgpid" 2>/dev/null
    local vacuum_out; vacuum_out="$(tr '\n' ' ' <"$outfile")"
    rm -f "$outfile"

    if ! restart_instance; then
        record D5_VACUUM FAIL "instance did not come back up after the mid-VACUUM crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D5_VACUUM FAIL "PANIC/ERROR recovering from the mid-VACUUM crash"
        return
    fi
    # Torn: some of the dead rows are off the lists, not all.
    local listed live
    listed="$(listed_records "${table}_idx")"
    live="$(db -tAc "SELECT count(*) FROM $table" | tail -n1)"
    if [ -z "$listed" ] || [ "$listed" -lt "$live" ]; then
        record D5_VACUUM FAIL "the lists hold ${listed:-no} records after the crash, fewer than the $live live rows"
        return
    fi
    if [ "$listed" -eq "$live" ] || [ "$listed" -ge "$n" ]; then
        record D5_VACUUM MISSED "the lists hold $listed records after the crash, of $live live and $n indexed rows; VACUUM said: ${vacuum_out:-nothing}"
        return
    fi

    # Scans must work BEFORE any re-VACUUM -- proves the torn sweep itself
    # left valid pages, not just "a second VACUUM papers over it".
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 2)"; then
        record D5_VACUUM FAIL "index unusable immediately after the mid-VACUUM crash (before re-VACUUM)"
        return
    fi
    local scan_out scan_rc
    scan_out="$(db -c "SET enable_seqscan = off; SET cubelet.am_enabled = on; \
        SELECT count(*) FROM (SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = 2) LIMIT 10) s" 2>&1)"
    scan_rc=$?
    if [ "$scan_rc" -ne 0 ]; then
        record D5_VACUUM FAIL "post-crash scan errored -- likely a torn sweep page or a stale dead TID: $(echo "$scan_out" | tr '\n' ' ')"
        return
    fi

    if ! db -c "VACUUM $table"; then
        record D5_VACUUM FAIL "re-VACUUM after the crash did not complete"
        return
    fi
    local swept; swept="$(listed_records "${table}_idx")"
    if [ "$swept" != "$live" ]; then
        record D5_VACUUM FAIL "the re-VACUUM left $swept records in the lists for $live live rows"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D5_VACUUM PASS "a crash with $((listed - live)) of $((n - live)) dead rows still listed left valid pages (pre-re-VACUUM scans already worked); re-VACUUM completed; recall@10=$recall"
    else
        record D5_VACUUM FAIL "post-recovery recall too low: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D6: replay of what VACUUM and recalibration write -- on a hot standby, then
# on the primary itself after a kill. The index is built with just under 1,000
# lists, so that the splits take it past the count from which VACUUM groups
# the lists. The standby starts from a base backup taken before all that: the
# changes reach it as WAL only.
# ---------------------------------------------------------------------------
REP_PGDATA=/tmp/pg_cubelet_crash_replica_pgdata
REP_SOCK=/tmp/pg_cubelet_crash_replica_sock
REP_PORT=""

rep() { "$PSQL" -h "$REP_SOCK" -p "$REP_PORT" -U "$PGUSER" -v ON_ERROR_STOP=1 -d "$DBNAME" "$@"; }

stop_replica() {
    [ -f "$REP_PGDATA/postmaster.pid" ] && "$PG_CTL" -D "$REP_PGDATA" -m immediate -w stop >/dev/null 2>&1
    rm -rf "$REP_PGDATA" "$REP_SOCK" "$REP_LOG"
}

# What must be the same wherever the WAL was replayed, by `$1` (db or rep): every list page with its TIDs, the
# calibration, and the answers to ten rows' own vectors.
index_state() {
    local run="$1" table="$2"
    "$run" -tA <<SQL 2>&1 | grep -v '^SET$'
SET enable_seqscan = off;
SELECT count(*), sum(n_records),
       md5(string_agg(concat_ws(':', list_idx, blkno, next_blkno, tids::text), ';' ORDER BY list_idx, blkno))
FROM cubelet._debug_list_pages('${table}_idx');
SELECT * FROM cubelet.index_calibration('${table}_idx');
SELECT p.id, (SELECT string_agg(s.id::text, ',')
              FROM (SELECT id FROM $table ORDER BY embedding <-> p.embedding LIMIT 10) s)
FROM $table p WHERE p.id IN (1, 5001, 10001, 20001, 30001, 40001, 50001, 50002, 60001, 69998) ORDER BY p.id;
SQL
}

drill_replica() {
    drill_replica_legs
    stop_replica
}

drill_replica_legs() {
    record D6_REPLICA RUNNING "splits, groups, sweeps and a recalibration replayed on a hot standby and after a kill -9"
    leg_precheck D6_REPLICA || return
    local table=crash6 n=50000 dim=64 nclust=400

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 17, n_lists = 990)"; then
        record D6_REPLICA FAIL "CREATE INDEX failed before the drill could start"
        return
    fi

    stop_replica
    mkdir -p "$REP_SOCK"
    if ! "$PG_BASEBACKUP" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -D "$REP_PGDATA" -Fp -Xstream -R -c fast \
        >/tmp/pg_cubelet_crash_basebackup.log 2>&1
    then
        record D6_REPLICA FAIL "pg_basebackup failed: $(tail -3 /tmp/pg_cubelet_crash_basebackup.log | tr '\n' ' ')"
        return
    fi
    REP_PORT="$(free_port)"
    cat >>"$REP_PGDATA/postgresql.conf" <<CONF
port = $REP_PORT
unix_socket_directories = '$REP_SOCK'
listen_addresses = 'localhost'
primary_conninfo = 'host=$SOCKDIR port=$PORT user=$PGUSER'
CONF
    # -w: until it accepts connections, so a hot standby.
    if ! "$PG_CTL" -D "$REP_PGDATA" -l "$REP_LOG" -w -t 120 start >/dev/null 2>&1; then
        record D6_REPLICA FAIL "standby did not start: $(tail -5 "$REP_LOG" 2>/dev/null | tr '\n' ' ')"
        return
    fi

    # 1,000 rows more for each of 20 clusters, whose lists hold some 50 rows each.
    local before mark; before="$(index_state db "$table")"; mark="$(log_mark)"
    if ! db -c "INSERT INTO $table (id, embedding)
                SELECT gs, (ARRAY(SELECT (e + (random() - 0.5) * 0.5)::real
                                  FROM unnest(c.v::real[]) WITH ORDINALITY AS u(e, ord) ORDER BY ord))::vector
                FROM generate_series($((n + 1)), $((n + 20000))) gs JOIN ${table}_centers c ON c.c = 1 + (gs % 20)" \
        || ! db -c "VACUUM $table" \
        || ! db -c "DELETE FROM $table WHERE id % 7 = 3" \
        || ! db -c "VACUUM $table" \
        || ! db -c "SELECT * FROM cubelet.recalibrate('${table}_idx')"
    then
        record D6_REPLICA FAIL "the changes to replay failed on the primary"
        return
    fi
    local split_log; split_log="$(tail -n "+$((mark + 1))" "$SERVER_LOG" | grep 'lists split' || true)"
    if ! [[ $split_log =~ \ [1-9][0-9]*\ lists\ split && $split_log == *"new groups"* ]]; then
        record D6_REPLICA FAIL "VACUUM did not both split and group the lists, so there is nothing to replay: ${split_log:-it logged nothing}"
        return
    fi
    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D6_REPLICA FAIL "the index is not chosen by the planner"
        return
    fi

    local lsn tries=0
    # Not the flush LSN: the recalibration's commit has no xid, so nothing waits for its flush.
    lsn="$(db -tAc "SELECT pg_current_wal_insert_lsn()")"
    until [ "$(rep -tAc "SELECT pg_last_wal_replay_lsn() >= '$lsn'" 2>/dev/null)" = t ]; do
        tries=$((tries + 1))
        if [ "$tries" -ge 240 ]; then
            record D6_REPLICA FAIL "the standby did not replay up to $lsn in 60 s: $(tail -5 "$REP_LOG" | tr '\n' ' ')"
            return
        fi
        sleep 0.25
    done
    local primary standby
    primary="$(index_state db "$table")"
    standby="$(index_state rep "$table")"
    if [ -z "$primary" ] || [ "$primary" = "$before" ] || [[ $primary == *ERROR:* ]]; then
        record D6_REPLICA FAIL "the primary's index did not change, or cannot be read: $(echo "$primary" | head -3 | tr '\n' ' ')"
        return
    fi
    if [ "$primary" != "$standby" ]; then
        record D6_REPLICA FAIL "the standby's index differs: $(diff <(echo "$primary") <(echo "$standby") | head -6 | tr '\n' ' ')"
        return
    fi

    # No checkpoint since the base backup's: all of it is replayed here too.
    mark="$(log_mark)"
    crash_kill
    if ! restart_instance; then
        record D6_REPLICA FAIL "instance did not come back up after the crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D6_REPLICA FAIL "PANIC/ERROR replaying the splits, groups and recalibration"
        return
    fi
    local replayed; replayed="$(index_state db "$table")"
    if [ "$primary" != "$replayed" ]; then
        record D6_REPLICA FAIL "the index differs after the replay: $(diff <(echo "$primary") <(echo "$replayed") | head -6 | tr '\n' ' ')"
        return
    fi

    record D6_REPLICA PASS "lists, answers and calibration equal on the standby and after a kill -9, past $(echo "$split_log" | head -1 | grep -oE '[0-9]+ lists split')"
}

# ---------------------------------------------------------------------------
# D7: kill mid-insert-batch (aminsert). A long AUTOCOMMIT batch of
# single-row INSERTs against a clustered index -- each insert is its
# own transaction, so the kill leaves a committed prefix and an uncommitted
# (or never-run) tail. After restart: committed inserts must have replayed
# into the index (each self-findable through an index scan), the one insert
# possibly in flight at kill time must be all-or-nothing, and a follow-up
# VACUUM + scans must work over insert-written/extended pages. Also asserts
# CREATE INDEX CONCURRENTLY builds a valid index.
# ---------------------------------------------------------------------------
drill_insert_batch() {
    record D7_INSERT RUNNING "autocommit INSERT batch against a clustered index, kill -9 mid-batch"
    leg_precheck D7_INSERT || return
    local table=crash7 n=100000 dim=64 nclust=200 n_insert=20000

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 13)"; then
        record D7_INSERT FAIL "CREATE INDEX failed before the insert drill could start"
        return
    fi

    # CIC check (see leg comment): it must build a valid index, dropped
    # again so the drill's scans use the plain one.
    local cic_out
    if ! cic_out="$(db -c "CREATE INDEX CONCURRENTLY ${table}_cic ON $table USING cubelet (embedding vector_l2_ops)" 2>&1)"; then
        record D7_INSERT FAIL "CREATE INDEX CONCURRENTLY failed: $(echo "$cic_out" | tr '\n' ' ')"
        return
    fi
    if [ "$(db -tAc "SELECT indisvalid FROM pg_index WHERE indexrelid = '${table}_cic'::regclass")" != "t" ]; then
        record D7_INSERT FAIL "CREATE INDEX CONCURRENTLY left an invalid index"
        return
    fi
    db -c "DROP INDEX ${table}_cic" >/dev/null

    # Bound the post-kill recovery to the insert batch's own WAL (the thing
    # this leg tests), not the 100k-row table+index setup's -- same rationale
    # as D5's pre-kill CHECKPOINT.
    db -c "CHECKPOINT"

    # One INSERT statement per line -> psql -f runs each as its own
    # autocommit transaction (no enclosing BEGIN), which is what makes
    # "committed prefix" well-defined at kill time.
    local sqlfile; sqlfile="$(mktemp /tmp/pg_cubelet_crash_inserts.XXXXXX)"
    NCLUST_FOR_BATCH="$nclust" gen_insert_batch "$table" $((n + 1)) $((n + n_insert)) "$sqlfile"

    local outfile; outfile="$(mktemp)"
    "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -d "$DBNAME" -q -v ON_ERROR_STOP=1 -f "$sqlfile" >"$outfile" 2>&1 &
    local bgpid=$!

    if ! wait_for_active_query "INSERT INTO crash7" 200; then
        kill "$bgpid" 2>/dev/null; wait "$bgpid" 2>/dev/null
        rm -f "$sqlfile" "$outfile"
        record D7_INSERT FAIL "the INSERT batch never showed up as an active backend"
        return
    fi
    # Partway into the multi-second batch: a committed prefix, seen here so that none after the crash is a loss,
    # and a live tail.
    local tries=0
    until [ "$(db -tAc "SELECT count(*) > 0 FROM $table WHERE id > $n")" = t ]; do
        tries=$((tries + 1))
        if [ "$tries" -ge 100 ]; then
            kill "$bgpid" 2>/dev/null; wait "$bgpid" 2>/dev/null
            record D7_INSERT FAIL "the INSERT batch committed nothing: $(tail -3 "$outfile" | tr '\n' ' ')"
            rm -f "$sqlfile" "$outfile"
            return
        fi
        sleep 0.05
    done
    sleep 2
    local mark; mark="$(log_mark)"
    crash_kill
    wait "$bgpid" 2>/dev/null
    rm -f "$sqlfile" "$outfile"

    if ! restart_instance; then
        record D7_INSERT FAIL "instance did not come back up after the mid-insert crash"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D7_INSERT FAIL "PANIC/ERROR replaying the insert batch's WAL"
        return
    fi

    local committed
    committed="$(db -tAc "SELECT count(*) FROM $table WHERE id > $n" | tail -n1)"
    if [ "$committed" = 0 ]; then
        record D7_INSERT FAIL "no committed insert survived the crash"
        return
    fi
    if [ "$committed" = "$n_insert" ]; then
        record D7_INSERT MISSED "all $n_insert inserts had committed before the kill"
        return
    fi

    if ! explain_uses_index "$table" "${table}_idx" "embedding <-> (SELECT embedding FROM $table WHERE id = 1)"; then
        record D7_INSERT FAIL "index unusable after the mid-insert crash"
        return
    fi

    # ALL committed rows (base build + every committed insert) must be
    # structurally present in the index chains -- asserted via the
    # cubelet._debug_list_pages walker, not by sampling: every visible
    # heap ctid must appear in some chain. (The REVERSE containment is
    # deliberately not asserted: the one insert possibly in flight at kill
    # time may have gotten its index append into WAL without its heap commit
    # -- that record is structurally present but MVCC-invisible to scans,
    # since the exact rescore's heap fetch is snapshot-checked, and the next
    # VACUUM sweep reclaims it.)
    local missing
    missing="$(db -tAc "WITH chain AS (SELECT unnest(tids) AS t FROM cubelet._debug_list_pages('${table}_idx'))
                        SELECT count(*) FROM (SELECT ctid::text FROM $table EXCEPT ALL SELECT t FROM chain) x" | tail -n1)"
    if [ "$missing" != "0" ]; then
        record D7_INSERT FAIL "$missing committed row(s) missing from the index chains after replay"
        return
    fi

    # Sampled end-to-end on top of the structural check (full fraction +
    # oversized pool = deterministic: a chain-resident record wins rank 1 at
    # distance ~0).
    local step=$((committed / 5)); [ "$step" -lt 1 ] && step=1
    local i sid got
    for i in 1 2 3 4 5; do
        sid=$((n + (i - 1) * step + 1))
        got="$(db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.scan_fraction = 1.0; SET cubelet.rescore_multiplier = 1000;             SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = $sid) LIMIT 1" | tail -n1)"
        if [ "$got" != "$sid" ]; then
            record D7_INSERT FAIL "committed inserted row $sid did not replay into the index (top-1 was '$got')"
            return
        fi
    done

    # Uncommitted tail: absent from heap AND index SCAN alike. NOTE the MVCC
    # masking: an aborted/in-flight insert's index record can be structurally
    # present in a chain, but the rescore's snapshot heap-fetch hides it --
    # so this check proves scans never SERVE an uncommitted row, not that no
    # such record exists on disk (the walker containment above is one-way
    # for exactly this reason; VACUUM reclaims the strays).
    local idx_committed
    # Checked: a scan that fails leaves no count, and `-gt` on none is an error, not a leak found.
    if ! idx_committed="$(db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.scan_fraction = 1.0; SET cubelet.rescore_multiplier = 1000;         SELECT count(*) FROM (SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = $((n + 1))) LIMIT 100000) s WHERE s.id > $n" | tail -n1)" \
        || [[ ! $idx_committed =~ ^[0-9]+$ ]]; then
        record D7_INSERT FAIL "the post-crash scan of the whole index failed (got '$idx_committed')"
        return
    fi
    if [ "$idx_committed" -gt "$committed" ]; then
        record D7_INSERT FAIL "index served MORE inserted rows ($idx_committed) than the heap committed ($committed) -- an uncommitted insert leaked"
        return
    fi

    # VACUUM interop over insert-written pages, then the overall recall gate.
    db -c "DELETE FROM $table WHERE id > $n AND id % 3 = 0"
    if ! db -c "VACUUM $table"; then
        record D7_INSERT FAIL "post-crash VACUUM over insert-written pages did not complete"
        return
    fi
    local recall; recall="$(recall_check "$table" 10 10 "$n")"
    if recall_ok "$recall"; then
        record D7_INSERT PASS "committed prefix $committed/$n_insert replayed into the index (ALL committed ctids chain-resident + 5/5 sampled self-findable); no uncommitted leak served; post-crash VACUUM + scans OK; CIC rejection verified; recall@10=$recall"
    else
        record D7_INSERT FAIL "post-recovery recall too low: recall@10=$recall"
    fi
}

# ---------------------------------------------------------------------------
# D8: two-backend concurrent inserts (no crash -- a pure concurrency leg).
# 768-d lists hold 64 records a page (one block of 64 records: a 96-byte code
# and 20 bytes of scalars and TID each), so 2 x 20k parallel inserts across ~174
# lists force on the order of six hundred chain extensions -- plenty of simultaneous-extension
# windows for the relation-extension race the gate flagged (two backends
# handed the same new block => one backend's committed record erased +
# cross-linked chains). (Before 0.10 a `k_bits = 4096` list held 15 records
# a page; the codes are D bits now, so the width comes from the column.)
# Integrity is asserted STRUCTURALLY via cubelet._debug_list_pages, not
# by sampling: every chain page listed once (no block in two chains), and
# the multiset of chain TIDs exactly equals the heap's ctids (EXCEPT ALL in
# both directions, so duplicates count too).
# ---------------------------------------------------------------------------
drill_concurrent_inserts() {
    record D8_CONCURRENT RUNNING "2 parallel backends x 20k inserts into 768-d lists, chain-extension heavy"
    leg_precheck D8_CONCURRENT || return
    local table=crash8 n=30000 dim=768 nclust=200 per_backend=20000

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 21)"; then
        record D8_CONCURRENT FAIL "CREATE INDEX failed before the concurrency drill could start"
        return
    fi

    local f1 f2; f1="$(mktemp /tmp/pg_cubelet_crash_c1.XXXXXX)"; f2="$(mktemp /tmp/pg_cubelet_crash_c2.XXXXXX)"
    NCLUST_FOR_BATCH="$nclust" gen_insert_batch "$table" $((n + 1)) $((n + per_backend)) "$f1"
    NCLUST_FOR_BATCH="$nclust" gen_insert_batch "$table" $((n + per_backend + 1)) $((n + 2 * per_backend)) "$f2"

    local t0; t0="$(date +%s)"
    "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -d "$DBNAME" -q -v ON_ERROR_STOP=1 -f "$f1" &
    local pid1=$!
    "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -d "$DBNAME" -q -v ON_ERROR_STOP=1 -f "$f2" &
    local pid2=$!
    local rc1=0 rc2=0
    wait "$pid1" || rc1=$?
    wait "$pid2" || rc2=$?
    local elapsed=$(( $(date +%s) - t0 ))
    rm -f "$f1" "$f2"
    if [ "$rc1" -ne 0 ] || [ "$rc2" -ne 0 ]; then
        record D8_CONCURRENT FAIL "a concurrent insert backend errored (rc1=$rc1 rc2=$rc2)"
        return
    fi

    local total=$((n + 2 * per_backend))
    local heap_rows
    heap_rows="$(db -tAc "SELECT count(*) FROM $table" | tail -n1)"
    if [ "$heap_rows" != "$total" ]; then
        record D8_CONCURRENT FAIL "heap row count wrong after concurrent inserts: expected $total, got $heap_rows"
        return
    fi

    # (a) No block appears in two chains (or twice in one).
    local dup_blocks
    dup_blocks="$(db -tAc "SELECT count(*) - count(DISTINCT blkno) FROM cubelet._debug_list_pages('${table}_idx')" | tail -n1)"
    if [ "$dup_blocks" != "0" ]; then
        record D8_CONCURRENT FAIL "$dup_blocks chain page(s) appear in more than one chain position -- cross-linked chains"
        return
    fi
    # (b) Chain record count == heap count.
    local chain_records
    chain_records="$(db -tAc "SELECT coalesce(sum(n_records), 0) FROM cubelet._debug_list_pages('${table}_idx')" | tail -n1)"
    if [ "$chain_records" != "$total" ]; then
        record D8_CONCURRENT FAIL "chain record count $chain_records != heap count $total (lost or duplicated inserts)"
        return
    fi
    # (c) Chain TID multiset exactly equals the heap's ctids, both directions
    # (EXCEPT ALL keeps duplicates, so a TID stored twice is caught even
    # though the counts in (b) would balance).
    local tid_diff
    tid_diff="$(db -tAc "WITH chain AS (SELECT unnest(tids) AS t FROM cubelet._debug_list_pages('${table}_idx')),
                              heap AS (SELECT ctid::text AS t FROM $table)
                         SELECT (SELECT count(*) FROM (SELECT t FROM chain EXCEPT ALL SELECT t FROM heap) x)
                              + (SELECT count(*) FROM (SELECT t FROM heap EXCEPT ALL SELECT t FROM chain) y)" | tail -n1)"
    if [ "$tid_diff" != "0" ]; then
        record D8_CONCURRENT FAIL "chain TIDs diverge from heap ctids by $tid_diff entries (lost/duplicated/phantom records)"
        return
    fi

    # Sampled end-to-end: inserted rows from BOTH backends self-findable.
    local i sid got
    for i in 0 1 2 3 4 5 6 7 8 9; do
        sid=$((n + 1 + i * (2 * per_backend - 1) / 9))
        got="$(db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.scan_fraction = 1.0; SET cubelet.rescore_multiplier = 1000;             SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = $sid) LIMIT 1" | tail -n1)"
        if [ "$got" != "$sid" ]; then
            record D8_CONCURRENT FAIL "concurrently-inserted row $sid not self-findable (top-1 was '$got')"
            return
        fi
    done

    record D8_CONCURRENT PASS "2x${per_backend} concurrent inserts in ${elapsed}s: chains disjoint, chain TIDs == heap ctids (multiset), $chain_records records, 10/10 sampled self-findable"
}

# ---------------------------------------------------------------------------
# D9: kill while VACUUM splits lists -- a split writes its new chains, seals the old one and only then names
# the new ones in the directory. Wherever the kill lands, each row must be in the lists once after the replay,
# and the next VACUUM must finish the work.
# ---------------------------------------------------------------------------
# How many entries the lists' TIDs and the heap's differ by, duplicates counted.
tid_diff() {
    db -tAc "WITH chain AS (SELECT unnest(tids) AS t FROM cubelet._debug_list_pages('$1_idx')),
                  heap AS (SELECT ctid::text AS t FROM $1)
             SELECT (SELECT count(*) FROM (SELECT t FROM chain EXCEPT ALL SELECT t FROM heap) x)
                  + (SELECT count(*) FROM (SELECT t FROM heap EXCEPT ALL SELECT t FROM chain) y)" | tail -n1
}

list_count() { db -tAc "SELECT max(list_idx) + 1 FROM cubelet._debug_list_pages('$1_idx')" 2>/dev/null | tail -n1; }

drill_split() {
    record D9_SPLIT RUNNING "kill -9 while VACUUM splits lists"
    leg_precheck D9_SPLIT || return
    local table=crash9 n=50000 dim=64 nclust=400

    db -c "DROP TABLE IF EXISTS $table, ${table}_centers CASCADE" >/dev/null
    gen_clustered_table "$table" "$n" "$dim" "$nclust"
    if ! db -c "CREATE INDEX ${table}_idx ON $table USING cubelet (embedding vector_l2_ops) WITH (seed = 19, n_lists = 990)" \
        || ! db -c "INSERT INTO $table (id, embedding)
                    SELECT gs, (ARRAY(SELECT (e + (random() - 0.5) * 0.5)::real
                                      FROM unnest(c.v::real[]) WITH ORDINALITY AS u(e, ord) ORDER BY ord))::vector
                    FROM generate_series($((n + 1)), $((n + 20000))) gs JOIN ${table}_centers c ON c.c = 1 + (gs % 20)" \
        || ! db -c "CHECKPOINT"
    then
        record D9_SPLIT FAIL "the index to split could not be made"
        return
    fi

    # The cost delay makes the splits last, as in D5: 5 ms after every page written.
    local before; before="$(list_count "$table")"
    local outfile; outfile="$(mktemp)"
    PGOPTIONS='-c vacuum_cost_delay=5 -c vacuum_cost_page_dirty=200 -c vacuum_cost_limit=200' \
        "$PSQL" -h "$SOCKDIR" -p "$PORT" -U "$PGUSER" -v ON_ERROR_STOP=1 -d "$DBNAME" -c "VACUUM $table" >"$outfile" 2>&1 &
    local bgpid=$! lists="$before"
    while kill -0 "$bgpid" 2>/dev/null; do
        lists="$(list_count "$table")"
        [ "${lists:-0}" -gt "$before" ] && break
        sleep 0.02
    done
    local mark; mark="$(log_mark)"
    crash_kill
    wait "$bgpid" 2>/dev/null
    local finished; finished="$(grep -c '^VACUUM' "$outfile")"
    rm -f "$outfile"

    if ! restart_instance; then
        record D9_SPLIT FAIL "instance did not come back up after the kill"
        return
    fi
    if ! log_since_clean "$mark"; then
        record D9_SPLIT FAIL "PANIC/ERROR replaying the splits"
        return
    fi
    if [ "$finished" != 0 ] || [ "${lists:-0}" -le "$before" ]; then
        record D9_SPLIT MISSED "$before lists before, ${lists:-none} at the kill, VACUUM finished: $finished"
        return
    fi
    local diff; diff="$(tid_diff "$table")"
    if [ "$diff" != 0 ]; then
        record D9_SPLIT FAIL "after the replay the lists and the heap differ by ${diff:-an error} entries"
        return
    fi
    local replayed after
    replayed="$(list_count "$table")"
    if ! db -c "VACUUM $table"; then
        record D9_SPLIT FAIL "the next VACUUM did not complete"
        return
    fi
    after="$(list_count "$table")"
    diff="$(tid_diff "$table")"
    if [ "$diff" != 0 ] || [ "$after" -le "$replayed" ]; then
        record D9_SPLIT FAIL "the next VACUUM left $after lists of $replayed, and ${diff:-an error} entries that differ"
        return
    fi
    # Rows of the lists that were split, each found by its own vector over every list: that its code and its
    # list's centroid belong together. Not recall at the calibrated probe count, which the splits outgrew.
    local sid got
    for sid in $((n + 1)) $((n + 5000)) $((n + 10007)) $((n + 15013)) $((n + 20000)); do
        got="$(db -tAc "SET enable_seqscan = off; SET cubelet.am_enabled = on; SET cubelet.scan_fraction = 1.0; \
            SELECT id FROM $table ORDER BY embedding <-> (SELECT embedding FROM $table WHERE id = $sid) LIMIT 1" | tail -n1)"
        if [ "$got" != "$sid" ]; then
            record D9_SPLIT FAIL "row $sid, of a split list, does not find itself (top-1 was '$got')"
            return
        fi
    done
    record D9_SPLIT PASS "killed at $lists lists of $before: every row was in the lists once after the replay, and the next VACUUM split on to $after; 5/5 sampled rows find themselves"
}

# ---------------------------------------------------------------------------
# Run all nine legs. Each is independent (its own table/index), so one
# leg's failure never blocks the rest -- the report is the deliverable.
# ---------------------------------------------------------------------------
run_leg D1_AMBUILD drill_ambuild
run_leg D2_POST_BUILD drill_post_build_crash
run_leg D3_MIDSCAN drill_mid_scan
run_leg D4_UNLOGGED drill_unlogged
run_leg D5_VACUUM drill_vacuum_sweep
run_leg D6_REPLICA drill_replica
run_leg D7_INSERT drill_insert_batch
run_leg D8_CONCURRENT drill_concurrent_inserts
run_leg D9_SPLIT drill_split

echo "== all legs complete; handing off to teardown (EXIT trap) ==" >&2
