//! `cubelet.index_maintenance` and `_maintenance_attempt`: the
//! schedule's DDL and the reads and writes a round makes of it.

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use super::concurrent::REBUILD_LOCK_WAIT_MS;
use super::leftovers::move_schedule;
use crate::{
    errors::Notice,
    pg::{self, DbText},
    spi::read_one,
};

// Not a `pg_extension_config_dump` table: a restore loads such rows
// before it creates the indexes they name, so `regclass` input fails
// and takes the whole restore with it (`pg_restore -1`).
extension_sql!(
    r#"
        CREATE TABLE cubelet.index_maintenance (
            index_relid REGCLASS PRIMARY KEY,
            -- The search debt to warn at, in rebuilds
            -- (`maintain::debt`). The cast: `pg_catalog` has no
            -- `float8 > int4`, so without it the CHECK would store
            -- one planted in the script's `search_path`.
            debt_threshold DOUBLE PRECISION NOT NULL DEFAULT 1
                CHECK (debt_threshold > 0::DOUBLE PRECISION),
            -- The role `cubelet.schedule_maintenance` verified as
            -- owning (or being superuser over) the index's table at
            -- scheduling time, or the worker's own for a flat index
            -- it scheduled itself: an audit trail for who
            -- authorized this policy, independent of
            -- `_maintenance_attempt`'s own choice of which identity
            -- actually runs the REINDEX (see that function's
            -- rustdoc: it re-resolves the CURRENT table owner fresh,
            -- every round, rather than trusting this column not to
            -- have gone stale).
            scheduled_by REGROLE NOT NULL,
            queue_parked BOOLEAN NOT NULL DEFAULT FALSE,
            parked_reason TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            last_checked_at TIMESTAMP WITH TIME ZONE,
            last_maintained_at TIMESTAMP WITH TIME ZONE,
            last_drift_fraction DOUBLE PRECISION,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT
                NOW(),
            -- The ledger of the index file (`relfilenode`) it was
            -- opened for: a rebuild starts another. Work is in
            -- rebuilds.
            ledger_file OID,
            -- `idx_scan` at the last round.
            searches BIGINT NOT NULL DEFAULT 0,
            -- Read in excess since the build.
            debt DOUBLE PRECISION NOT NULL DEFAULT 0,
            -- Read since the last shadow test.
            untested DOUBLE PRECISION NOT NULL DEFAULT 0,
            -- The reading that stands for no excess, and the excess
            -- averaged over the tests.
            zero_reading DOUBLE PRECISION,
            overread DOUBLE PRECISION NOT NULL DEFAULT 0,
            -- Whether they ran on `calibration_queries`.
            real_queries BOOLEAN NOT NULL DEFAULT FALSE,
            -- Whether the last test was put off, as they could not
            -- be read.
            put_off BOOLEAN NOT NULL DEFAULT FALSE,
            -- The WAL timeline `searches` was counted on: another
            -- after a failover, whose count is another server's.
            timeline BIGINT NOT NULL DEFAULT 0,
            -- A rebuild of the worker's under way: the index's table
            -- and name, by which a REINDEX CONCURRENTLY's copy is
            -- found if the schedule could not be moved at its end.
            -- Still there at the next one, that rebuild was cut off.
            rebuild_table OID,
            rebuild_name NAME,
            -- `inserted_since_build` and the records in the lists at
            -- the last test, NULL before one.
            tested_inserted BIGINT,
            tested_records BIGINT,
            -- The same when the worker last measured the probe count,
            -- NULL while it is the build's, and the full transaction
            -- id to measure it once more after.
            calibrated_inserted BIGINT,
            calibrated_records BIGINT,
            calibrate_after BIGINT,
            -- No rebuild before: one on this table, or this index's
            -- drop of an earlier copy, failed on what may pass, or
            -- this index's rebuilds were cut off.
            retry_after TIMESTAMP WITH TIME ZONE,
            -- The index file the worker last warned is due for a
            -- rebuild, and its debt then.
            warned_file OID,
            warned_debt DOUBLE PRECISION
        );

        REVOKE ALL ON cubelet.index_maintenance FROM PUBLIC;
    "#,
    name = "pg_cubelet_index_maintenance",
    requires = [cubelet],
);

// The shadow test and the REINDEX inside one plpgsql `EXCEPTION`
// block (`maintain` module docs). The function runs as the worker,
// so no per-index grant is needed; the test's read of
// `calibration_queries` (`debt::draw_queries`) and the REINDEX run
// as the table's current owner (`SET ROLE`, resolved each attempt),
// so Postgres's own checks apply to that role instead of the
// worker's superuser.
// A failure's rollback undoes the `SET ROLE`; `SET ROLE NONE` covers
// the success path. The function's `SET search_path` pins name
// resolution for the whole call, restored on any exit.
extension_sql!(
    r#"
        CREATE FUNCTION cubelet._maintenance_attempt(
            p_index_relid oid,
            -- Whether to REINDEX an index found due, blocking writes:
            -- only with `cubelet.maintain_concurrently` off. A
            -- function cannot run REINDEX CONCURRENTLY: by default
            -- the worker does, after this has found the index due.
            p_rebuild boolean,
            -- Whether the index is due by its growth (`maintain`,
            -- "Trigger"), NULL for one its search debt decides.
            p_due boolean,
            -- How long the REINDEX waits for a lock where the
            -- database sets no lock_timeout, in ms.
            p_lock_wait integer,
            -- NULL: passed over, a lock it needs is held; `error`
            -- says which, if a wait for it ran out.
            OUT due boolean,
            OUT reindexed boolean,
            OUT gone boolean,
            OUT error text,
            -- Whether the REINDEX gave up on a lock, or came after
            -- a rename.
            OUT gave_up boolean)
            LANGUAGE plpgsql
            SET search_path = pg_catalog, pg_temp
            AS $$
        DECLARE
            v_schema name;
            v_index name;
            v_owner name;
            v_lock_timeout text;
            v_rebuilding boolean := FALSE;
        BEGIN
            due := FALSE;
            reindexed := FALSE;
            gone := FALSE;
            error := NULL;
            gave_up := FALSE;
            -- Resolves the CURRENT schema-qualified name AND the
            -- underlying table's CURRENT owner straight from the
            -- catalogs rather than `p_index_relid::regclass::text`
            -- (whose rendering depends on the CALLER's `search_path`,
            -- unqualified whenever the index's schema happens to be
            -- on it) or the `scheduled_by` column (which can go stale
            -- if ownership changes after scheduling): `%I.%I`/`%I`
            -- below are always unambiguous, and this doubles as the
            -- existence check `_maintenance_attempt` needs anyway.
            SELECT
                n.nspname,
                c.relname,
                pg_catalog.pg_get_userbyid(t.relowner)
            INTO
                v_schema,
                v_index,
                v_owner
            FROM
                pg_catalog.pg_class c
                JOIN pg_catalog.pg_namespace n ON n.oid =
                    c.relnamespace
                JOIN pg_catalog.pg_index x ON x.indexrelid = c.oid
                JOIN pg_catalog.pg_class t ON t.oid = x.indrelid
            WHERE
                c.oid = p_index_relid;
            IF v_schema IS NULL THEN
                gone := TRUE;
                RETURN;
            END IF;
            due := COALESCE(p_due, cubelet._settle_debt
                (p_index_relid));
            IF due AND p_rebuild THEN
                v_rebuilding := TRUE;
                -- The rebuild has a limit of its own, not the
                -- worker's (`worker::join`).
                v_lock_timeout := pg_catalog.current_setting(
                    'lock_timeout');
                PERFORM pg_catalog.set_config('lock_timeout',
                    COALESCE(NULLIF(s.reset_val, '0'),
                    p_lock_wait::text), TRUE)
                FROM pg_catalog.pg_settings AS s
                WHERE
                    s.name = 'lock_timeout';
                -- The REINDEX looks the name up: another index the
                -- owner gave it since would run the functions it
                -- indexes here. The locks keep the name.
                IF NOT cubelet._lock_index_name(p_index_relid)
                    OR pg_catalog.to_regclass(pg_catalog.format(
                        '%I.%I', v_schema, v_index))::oid
                        IS DISTINCT FROM p_index_relid THEN
                    PERFORM pg_catalog.set_config('lock_timeout',
                        v_lock_timeout, TRUE);
                    gave_up := TRUE;
                    error := 'not rebuilt, as the index or its '
                        'schema was renamed, or the index dropped, '
                        'before the rebuild had its locks';
                    RETURN;
                END IF;
                EXECUTE pg_catalog.format('SET ROLE %I', v_owner);
                EXECUTE pg_catalog.format('REINDEX INDEX %I.%I',
                    v_schema, v_index);
                -- Not RESET, which goes back to a role the database
                -- sets (ALTER DATABASE .. SET role).
                SET ROLE NONE;
                PERFORM pg_catalog.set_config('lock_timeout',
                    v_lock_timeout, TRUE);
                reindexed := TRUE;
            END IF;
        EXCEPTION
            WHEN lock_not_available OR deadlock_detected THEN
                error := SQLERRM;
                gave_up := v_rebuilding;
                -- Outside the rebuild: passed over.
                IF NOT v_rebuilding THEN
                    due := NULL;
                END IF;
            -- OTHERS leaves a cancel out, and what the REINDEX runs
            -- of the table's owner may raise one: it would end the
            -- worker. A shutdown is no ERROR.
            WHEN OTHERS OR query_canceled THEN
                error := SQLERRM;
        END;
        $$;

        REVOKE EXECUTE ON FUNCTION cubelet._maintenance_attempt (oid,
            boolean, boolean, integer) FROM PUBLIC;
    "#,
    name = "pg_cubelet_maintenance_attempt",
    requires = [
        cubelet,
        "pg_cubelet_index_maintenance",
        _settle_debt,
        _lock_index_name
    ],
);

/// The schedules a round attempts: every one not parked, those that
/// failed last (`super::GIVE_UPS_PER_ROUND`).
pub(super) fn candidates() -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT index_relid::OID AS index_relid
                    FROM cubelet.index_maintenance
                    WHERE
                        NOT queue_parked
                        -- A dead copy: its schedule is to move
                        -- (`leftovers::swapped_out`), and a rebuild
                        -- would make it valid.
                        AND NOT EXISTS (
                                SELECT 1
                                FROM
                                    pg_catalog.pg_index AS x
                                JOIN
                                    pg_catalog.pg_class AS c
                                    ON c.oid = x.indexrelid
                                WHERE
                                    x.indexrelid = index_relid::OID
                                    AND NOT x.indisvalid
                                    AND c.relname
                                    ~ '_cc(new|old)[0-9]{0,9}$'
                            )
                    ORDER BY attempts, index_relid::OID
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: maintenance candidate scan failed")
            .map(|row| crate::spi::col(&row, "index_relid"))
            .collect()
    })
}

/// What an attempt that ran found, and did.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    NotDue,
    /// Due, and left to the caller (`rebuild` false).
    Due,
    /// Due, and rebuilt by the attempt.
    Rebuilt,
}

/// Why a rebuild failed.
pub(super) struct Failure {
    pub(super) message: String,
    pub(super) pause: Pause,
}

/// Whose next rebuild waits after a [`Failure`] ([`put_off`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pause {
    None,
    /// The index's: what failed is its own.
    Index,
    /// Those of all the table's indexes: another transaction was in
    /// the way, and likely is in theirs.
    Table,
}

/// How one `_maintenance_attempt` call ended.
pub(super) enum Attempt {
    /// The index was dropped since it was scheduled.
    Gone,
    /// The check or the REINDEX raised this.
    Failed(Failure),
    /// Not checked: a lock it needs is held, by this message.
    PassedOver(String),
    Checked(Outcome),
}

/// One `_maintenance_attempt`: finds `index_relid` due as `due`
/// says, by its growth, or without it brings its search ledger up to
/// date and finds it due once its debt reaches the threshold.
/// REINDEXes a due one if `rebuild`.
pub(super) fn attempt(
    index_relid: pg_sys::Oid,
    rebuild: bool,
    due: Option<bool>,
) -> Attempt {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet._maintenance_attempt($1, $2, $3, $4)
                "#,
                None,
                &[
                    index_relid.into(),
                    rebuild.into(),
                    due.into(),
                    REBUILD_LOCK_WAIT_MS.into(),
                ],
            )
            .expect("pg_cubelet: _maintenance_attempt call failed");
        let row = rows.next().expect(
            "pg_cubelet: _maintenance_attempt unexpectedly returned \
             no rows",
        );
        let gone = crate::spi::col::<bool>(&row, "gone");
        if gone {
            return Attempt::Gone;
        }
        let error = crate::spi::opt::<DbText>(&row, "error")
            .map(|error| error.to_string());
        let Some(due) = crate::spi::opt::<bool>(&row, "due") else {
            return Attempt::PassedOver(error.unwrap_or_else(|| {
                "the index or its table is locked".to_string()
            }));
        };
        if let Some(message) = error {
            return Attempt::Failed(Failure {
                message,
                pause: if crate::spi::col(&row, "gave_up") {
                    Pause::Table
                } else {
                    Pause::None
                },
            });
        }
        let reindexed = crate::spi::col::<bool>(&row, "reindexed");
        let outcome = match (due, reindexed) {
            (_, true) => Outcome::Rebuilt,
            (true, false) => Outcome::Due,
            (false, false) => Outcome::NotDue,
        };

        Attempt::Checked(outcome)
    })
}

/// Whether another backend of this database may run a `REINDEX
/// CONCURRENTLY`: its statement says so, or it shows none
/// (`track_activities` off). Read fresh: a check's transaction may
/// be long. Any statement of those two words counts, which only
/// delays a purge.
fn concurrent_reindex_may_run() -> bool {
    Spi::run("SELECT pg_catalog.pg_stat_clear_snapshot()")
        .expect("pg_cubelet: clearing the activity snapshot failed");

    Spi::get_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM pg_catalog.pg_stat_activity
                WHERE
                    datname = pg_catalog.current_database()
                    AND pid <> pg_catalog.pg_backend_pid()
                    AND (
                        (
                            state = 'disabled'
                            -- These run no REINDEX.
                            AND backend_type NOT IN (
                                'autovacuum worker', 'walsender'
                            )
                        )
                        OR (
                            state = 'active'
                            AND query
                            ~* '\mREINDEX\M.*\mCONCURRENTLY\M'
                        )
                    )
            )
        "#,
    )
    .expect("pg_cubelet: the running REINDEX lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Whether another transaction holds the row of `index_relid`'s
/// schedule (an open `cubelet.schedule_maintenance`): asked before
/// the work whose result could not be stored. By the row's `xmax`,
/// whose transaction holds a lock on its own id while it runs:
/// locking the row to find out would take a transaction id, in
/// every round of an idle server.
pub(super) fn held_by_another(index_relid: pg_sys::Oid) -> bool {
    read_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance AS m
                WHERE
                    m.index_relid::OID = $1
                    AND m.xmax <> 0
                    AND EXISTS (
                            SELECT 1
                            FROM pg_catalog.pg_locks AS l
                            WHERE
                                l.locktype = 'transactionid'
                                AND l.transactionid = m.xmax
                                AND l.mode = 'ExclusiveLock'
                                AND l.granted
                                -- A prepared transaction's has no
                                -- process.
                                AND l.pid IS DISTINCT
                                    FROM pg_catalog.pg_backend_pid()
                        )
            )
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: the schedule's lock lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Whether `index_relid`'s next rebuild waits ([`put_off`]).
pub(super) fn is_put_off(index_relid: pg_sys::Oid) -> bool {
    read_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID = $1
                    AND retry_after > NOW()
            )
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: the schedule's pause lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Minutes until the next rebuild after the `attempts`-th failure in
/// a row: ten, twice as many each time, a day at most.
fn pause_minutes(attempts: i32) -> i32 {
    let doublings = attempts.clamp(1, 9) - 1;

    (10 << doublings).min(24 * 60)
}

/// Has the next rebuild of `index_relid` wait, or those of all its
/// table's indexes, after `attempts` failures: every other table's
/// wait while it tries. A schedule another transaction holds is left
/// out. By the clock: a plain REINDEX waited in this transaction.
fn put_off(
    index_relid: pg_sys::Oid,
    pause: Pause,
    attempts: i32,
) {
    if pause == Pause::None {
        return;
    }
    let whole_table = pause == Pause::Table;
    let minutes = pause_minutes(attempts);
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance AS m
            SET
                retry_after = GREATEST(m.retry_after,
                    pg_catalog.clock_timestamp()
                    + $2 * INTERVAL '1 minute')
            WHERE
                m.index_relid IN (
                    SELECT o.index_relid
                    FROM
                        cubelet.index_maintenance AS o
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = o.index_relid::OID
                    WHERE
                        x.indexrelid = $1
                        OR ($3 AND x.indrelid = (
                                SELECT i.indrelid
                                FROM pg_catalog.pg_index AS i
                                WHERE
                                    i.indexrelid = $1
                            ))
                    FOR UPDATE OF o SKIP LOCKED
                )
        "#,
        &[index_relid.into(), minutes.into(), whole_table.into()],
    )
    .expect("pg_cubelet: putting a rebuild off failed");
    let others = if whole_table {
        " and of its table's other indexes"
    } else {
        ""
    };
    log!(
        "pg_cubelet: the next rebuild of index {}{others} waits \
         {minutes} minutes",
        shown_name(index_relid)
    );
}

/// Notes on the schedule of `index_relid` that the worker rebuilds
/// it (its table and name) or, with `None`, that it is done.
pub(super) fn note_rebuild(
    index_relid: pg_sys::Oid,
    rebuild: Option<(pg_sys::Oid, &DbText)>,
) {
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                rebuild_table = $2,
                rebuild_name = $3::NAME
            WHERE
                index_relid::OID = $1
        "#,
        &[
            index_relid.into(),
            rebuild.map(|(table, _)| table).into(),
            rebuild.map(|(_, name)| name.clone()).into(),
        ],
    )
    .expect("pg_cubelet: noting a rebuild failed");
}

/// Whether a rebuild of `index_relid` is noted ([`note_rebuild`]).
/// Before the next one, the last ended without a record.
pub(super) fn is_noted(index_relid: pg_sys::Oid) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID = $1
                    AND rebuild_name IS NOT NULL
            )
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: the rebuild note's lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Moves the schedule of `index_relid`, which is gone, to the copy
/// the worker's rebuild left in its place, and returns that. The
/// caller records the rebuild, which clears its note. `by_name`:
/// [`unmoved_copy`].
pub(super) fn move_to_copy(
    index_relid: pg_sys::Oid,
    by_name: bool,
) -> Option<pg_sys::Oid> {
    let copy = unmoved_copy(index_relid, by_name)?;
    move_schedule(index_relid, copy);

    Some(copy)
}

/// The valid, unscheduled pg_cubelet index that this worker's rebuild
/// built in place of `index_relid` or, if `by_name`, that has the
/// noted name and table ([`note_rebuild`]): an earlier worker built
/// it. Only once `index_relid` is gone: until then another index may
/// have the name.
fn unmoved_copy(
    index_relid: pg_sys::Oid,
    by_name: bool,
) -> Option<pg_sys::Oid> {
    Spi::get_one_with_args::<pg_sys::Oid>(
        r#"
            SELECT (
                SELECT c.oid
                FROM
                    cubelet.index_maintenance AS m
                JOIN
                    pg_catalog.pg_class AS c
                    ON c.oid = $2
                    OR ($3 AND c.relname = m.rebuild_name)
                JOIN
                    pg_catalog.pg_index AS x
                    ON x.indexrelid = c.oid
                    AND (
                        c.oid = $2
                        OR x.indrelid = m.rebuild_table
                    )
                JOIN
                    pg_catalog.pg_am AS a
                    ON a.oid = c.relam
                WHERE
                    m.index_relid::OID = $1
                    AND x.indisvalid
                    AND a.amname = 'cubelet'
                    AND NOT EXISTS (
                            SELECT 1
                            FROM cubelet.index_maintenance AS o
                            WHERE
                                o.index_relid::OID = c.oid
                        )
                ORDER BY c.oid = $2 DESC
                LIMIT 1
            )
        "#,
        &[
            index_relid.into(),
            super::carry::kept_copy(index_relid).into(),
            by_name.into(),
        ],
    )
    .expect("pg_cubelet: the rebuilt index's lookup failed")
}

/// Moves a schedule whose index no longer exists to the copy the
/// worker's rebuild left, or deletes it (dropped between
/// `schedule_maintenance` and this round). Not while a `REINDEX
/// CONCURRENTLY` may run: it drops the index it copied before its
/// trigger moves the schedule (`super::carry`), in another
/// transaction, and a later round asks again.
pub(super) fn purge_gone(index_relid: pg_sys::Oid) {
    if let Some(copy) = move_to_copy(index_relid, true) {
        record_success(copy, true, 0.0);

        return;
    }
    if concurrent_reindex_may_run() {
        debug1!(
            "pg_cubelet: the schedule of index oid {index_relid}, \
             which no longer exists, stays while a REINDEX \
             CONCURRENTLY may be running"
        );

        return;
    }
    let deleted = Spi::get_one_with_args::<i64>(
        r#"
            WITH d AS (
                DELETE FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID = $1::OID
                RETURNING 1
            )

            SELECT COUNT(*)
            FROM d
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: maintenance purge failed")
    .expect(
        "pg_cubelet: maintenance purge count(*) unexpectedly NULL",
    );

    if deleted > 0 {
        Notice::new(format!(
            "pg_cubelet: maintenance schedule for index oid \
             {index_relid} purged: the index no longer exists"
        ))
        .hint(
            "if a REINDEX CONCURRENTLY replaced it next to an index \
             of the same definition, the new one is unscheduled: \
             SELECT cubelet.schedule_maintenance('<index>')",
        )
        .warning();
    }
}

/// Records a failed attempt: increments `attempts`, sets
/// `last_error`, and — past `cubelet.maintenance_max_attempts`
/// consecutive failures — parks the schedule.
pub(crate) fn record_failure(
    index_relid: pg_sys::Oid,
    message: &str,
) {
    // Whatever becomes of the record.
    log_failure(index_relid, message);
    count_failure(
        index_relid,
        &Failure {
            message: message.to_string(),
            pause: Pause::None,
        },
    );
}

pub(super) fn log_failure(
    index_relid: pg_sys::Oid,
    message: &str,
) {
    log!(
        "pg_cubelet: maintenance of index {} failed: {message}",
        shown_name(index_relid)
    );
}

fn shown_name(index_relid: pg_sys::Oid) -> String {
    pg::relation_name(index_relid).map_or_else(
        || format!("oid {index_relid}"),
        |(schema, name)| {
            crate::errors::qualified(Some(&schema), &name)
        },
    )
}

/// [`record_failure`] without its line in the log.
pub(super) fn count_failure(
    index_relid: pg_sys::Oid,
    failure: &Failure,
) {
    let message = &*pg::storable(&failure.message);
    let attempts = Spi::get_one_with_args::<i32>(
        r#"
            WITH failed AS (
                UPDATE cubelet.index_maintenance
                SET
                    attempts = attempts + 1,
                    last_error = $2,
                    last_checked_at = NOW(),
                    rebuild_table = NULL,
                    rebuild_name = NULL
                WHERE
                    index_relid::OID = $1::OID
                RETURNING attempts
            )

            SELECT (
                SELECT attempts
                FROM failed
            )
        "#,
        &[index_relid.into(), message.into()],
    )
    .expect("pg_cubelet: maintenance failure record update failed");
    // Unscheduled meanwhile: nothing to record.
    let Some(attempts) = attempts else {
        return;
    };
    put_off(index_relid, failure.pause, attempts);

    if attempts >= crate::gucs::MAINTENANCE_MAX_ATTEMPTS.get() {
        Spi::run_with_args(
            r#"
                UPDATE cubelet.index_maintenance
                SET
                    queue_parked = TRUE,
                    parked_reason = $2
                WHERE
                    index_relid::OID = $1::OID
            "#,
            &[index_relid.into(), message.into()],
        )
        .expect("pg_cubelet: maintenance park update failed");
    }
}

/// Shows `message` as the last error of `index_relid`, whose check
/// failed for a reason that can pass: not counted, as ten rounds of
/// a full disk must not park it. Logged once while it stays.
pub(super) fn note_transient(
    index_relid: pg_sys::Oid,
    message: &str,
) {
    let is_new = Spi::get_one_with_args::<bool>(
        r#"
            WITH noted AS (
                UPDATE cubelet.index_maintenance
                SET
                    last_error = $2,
                    last_checked_at = NOW()
                WHERE
                    index_relid::OID = $1
                    AND last_error IS DISTINCT FROM $2
                RETURNING 1
            )

            SELECT EXISTS (
                SELECT 1
                FROM noted
            )
        "#,
        &[index_relid.into(), (&*pg::storable(message)).into()],
    )
    .expect("pg_cubelet: noting a failed check failed")
    .expect("pg_cubelet: EXISTS is NULL");
    if is_new {
        log_failure(index_relid, message);
    }
}

/// Whether a check that found nothing due is to be recorded: it
/// clears a failure or a note, or reads another drift, or the last
/// record is an hour old. Else each round would write every schedule
/// of an idle server.
fn is_news(
    index_relid: pg_sys::Oid,
    drift: f64,
) -> bool {
    read_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID = $1
                    AND (
                        attempts <> 0
                        OR last_error IS NOT NULL
                        OR rebuild_table IS NOT NULL
                        OR rebuild_name IS NOT NULL
                        OR last_drift_fraction IS DISTINCT FROM $2
                        OR last_checked_at IS NULL
                        OR last_checked_at
                            < NOW() - INTERVAL '1 hour'
                    )
            )
        "#,
        &[index_relid.into(), drift.into()],
    )
    .expect("pg_cubelet: the schedule's state lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// A successful attempt (REINDEX or not): resets the failure count.
/// After a rebuild the next round opens the new file's ledger.
pub(super) fn record_success(
    index_relid: pg_sys::Oid,
    reindexed: bool,
    drift: f64,
) {
    let drift = if reindexed {
        0.0
    } else {
        drift
    };
    if !reindexed && !is_news(index_relid, drift) {
        return;
    }
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 0,
                last_error = NULL,
                last_checked_at = NOW(),
                last_drift_fraction = $2,
                last_maintained_at = CASE WHEN $3 THEN NOW()
                    ELSE last_maintained_at END,
                debt = CASE WHEN $3 THEN 0 ELSE debt END,
                overread = CASE WHEN $3 THEN 0 ELSE overread END,
                retry_after = CASE WHEN $3 THEN NULL
                    ELSE retry_after END,
                rebuild_table = NULL,
                rebuild_name = NULL
            WHERE
                index_relid::OID = $1::OID
        "#,
        &[index_relid.into(), drift.into(), reindexed.into()],
    )
    .expect("pg_cubelet: maintenance success record update failed");
}

/// Notes that the worker warns that `index_relid` is due, and
/// returns its debt; `None` where it has: once a file of the index,
/// and `by_debt` again each time the debt has doubled.
fn note_warned(
    index_relid: pg_sys::Oid,
    by_debt: bool,
) -> Option<f64> {
    // Asked first: the UPDATE takes a transaction id though it finds
    // nothing, each round until the owner rebuilds the index.
    let warned = read_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    cubelet.index_maintenance AS m
                JOIN
                    pg_catalog.pg_class AS c
                    ON c.oid = m.index_relid::OID
                WHERE
                    c.oid = $1
                    AND m.warned_file = c.relfilenode
                    AND NOT COALESCE(
                            $2 AND m.debt >= 2 * m.warned_debt,
                            FALSE
                        )
            )
        "#,
        &[index_relid.into(), by_debt.into()],
    )
    .expect("pg_cubelet: the rebuild warning's lookup failed")
    .expect("pg_cubelet: EXISTS is NULL");
    if warned {
        return None;
    }

    Spi::get_one_with_args::<f64>(
        r#"
            WITH warned AS (
                UPDATE cubelet.index_maintenance AS m
                SET
                    warned_file = c.relfilenode,
                    warned_debt = m.debt
                FROM pg_catalog.pg_class AS c
                WHERE
                    m.index_relid::OID = $1
                    AND c.oid = $1
                    AND (
                        m.warned_file IS DISTINCT FROM c.relfilenode
                        OR ($2 AND m.debt >= 2 * m.warned_debt)
                    )
                RETURNING m.debt
            )

            SELECT (
                SELECT debt
                FROM warned
            )
        "#,
        &[index_relid.into(), by_debt.into()],
    )
    .expect("pg_cubelet: noting a rebuild warning failed")
}

/// Why an index is due for a rebuild that the worker leaves to its
/// owner.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Why {
    /// Its search debt reached the threshold (`super::debt`).
    Debt,
    /// Built flat, it outgrew its `small_n_threshold`, and is larger
    /// than the worker rebuilds (`cubelet.auto_rebuild_at`).
    Flat,
    /// With lists, it passed a size of that setting, and is larger.
    Size,
}

/// Warns in the server log that `index_relid` is due for a rebuild
/// ([`note_warned`]: not every round).
pub(super) fn warn_due(
    index_relid: pg_sys::Oid,
    why: Why,
) {
    let Some((schema, name)) = pg::relation_name(index_relid) else {
        return;
    };
    let Some(debt) = note_warned(index_relid, why == Why::Debt)
    else {
        return;
    };
    let reason = match why {
        Why::Debt => format!(
            "since its last build its searches have read {debt:.1} \
             rebuilds' worth of records more than a fresh index's \
             would"
        ),
        Why::Flat => "it was built flat and has grown to twice its \
                      small_n_threshold; it is larger than \
                      cubelet.auto_rebuild_at has the worker rebuild"
            .to_string(),
        Why::Size => "it has at least doubled since its last build; \
                      it is larger than cubelet.auto_rebuild_at has \
                      the worker rebuild"
            .to_string(),
    };
    Notice::new(format!(
        "pg_cubelet: index {} is due for a rebuild: {reason}",
        crate::errors::qualified(Some(&schema), &name)
    ))
    .hint(crate::spi::format_sql(
        "REINDEX INDEX CONCURRENTLY %I.%I;",
        &[&schema, &name],
    ))
    .warning();
}

/// Whether `index_relid`'s threshold is infinite, which opts an
/// index with lists out of every rebuild.
pub(super) fn is_exempt(index_relid: pg_sys::Oid) -> bool {
    read_one::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID = $1
                    AND debt_threshold = 'Infinity'
            )
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: the schedule's threshold lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Schedules `index_relid` at the default threshold in the
/// current role's name, and returns its name. `None`, and no row,
/// for an index dropped or made invalid (a `DROP INDEX
/// CONCURRENTLY` under way) since the round listed it, or
/// scheduled meanwhile.
pub(crate) fn schedule_by_worker(
    index_relid: pg_sys::Oid
) -> Option<DbText> {
    Spi::get_one_with_args::<DbText>(
        r#"
            WITH scheduled AS (
                INSERT INTO cubelet.index_maintenance (index_relid,
                    scheduled_by)
                SELECT
                    x.indexrelid::REGCLASS,
                    $2::OID::REGROLE
                FROM pg_catalog.pg_index AS x
                WHERE
                    x.indexrelid = $1
                    AND x.indisvalid
                ON CONFLICT (index_relid) DO NOTHING
                RETURNING index_relid
            )

            SELECT (
                SELECT index_relid::TEXT
                FROM scheduled
            )
        "#,
        // By oid: a name that needs quotes does not cast.
        &[index_relid.into(), pg::current_user().into()],
    )
    .expect("pg_cubelet: scheduling an outgrown index failed")
}

#[cfg(test)]
mod tests {
    use super::pause_minutes;

    #[test]
    fn a_pause_doubles_up_to_a_day() {
        let pauses: Vec<i32> = (1..=5).map(pause_minutes).collect();
        assert_eq!(pauses, [10, 20, 40, 80, 160]);
        assert_eq!(pause_minutes(8), 1_280);
        for later in [9, 10, i32::MAX] {
            assert_eq!(pause_minutes(later), 1_440, "{later}");
        }
    }
}
