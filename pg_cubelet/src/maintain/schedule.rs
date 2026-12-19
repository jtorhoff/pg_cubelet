//! The worker-driven schedule: `cubelet.index_maintenance`, one
//! round of attempts ([`run_round`]) and its status.

#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    panic::UnwindSafe,
};

use pgrx::{PgRelation, prelude::*, spi::Spi};

use super::{
    ACCESS_SHARE, Drift, compute_drift, flat_growth,
    require_native_index,
};
use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        metapage,
    },
    errors, guard, pg,
};

extension_sql!(
    r#"
        CREATE TABLE cubelet.index_maintenance (
            index_relid regclass PRIMARY KEY,
            drift_threshold double precision NOT NULL DEFAULT 0.2
                CHECK (drift_threshold > 0 AND drift_threshold <= 1),
            -- The role `cubelet.schedule_maintenance` verified as
            -- owning (or being superuser over) the index's table at
            -- scheduling time, or the worker's own for a flat index
            -- it scheduled itself — an audit trail for who
            -- authorized this policy, independent of
            -- `_maintenance_attempt`'s own choice of which identity
            -- actually runs the REINDEX (see that function's
            -- rustdoc: it re-resolves the CURRENT table owner fresh,
            -- every round, rather than trusting this column not to
            -- have gone stale).
            scheduled_by regrole NOT NULL,
            queue_parked boolean NOT NULL DEFAULT FALSE,
            parked_reason text,
            attempts int NOT NULL DEFAULT 0,
            last_error text,
            last_checked_at timestamptz,
            last_maintained_at timestamptz,
            last_drift_fraction double precision,
            created_at timestamptz NOT NULL DEFAULT now()
        );

        REVOKE ALL ON cubelet.index_maintenance FROM PUBLIC;

        -- State (an operator's standing maintenance policy per
        -- index): dumped.
        SELECT
            pg_catalog.pg_extension_config_dump(
                'cubelet.index_maintenance', '');
    "#,
    name = "pg_cubelet_index_maintenance",
    requires = [cubelet],
);

// The drift read and the REINDEX inside one plpgsql `EXCEPTION`
// block (module docs). The function runs as the worker, so no
// per-index grant is needed; only the REINDEX runs as the table's
// current owner (`SET ROLE`, resolved each attempt), so Postgres's
// own ownership check applies instead of the worker's superuser.
// A failure's rollback undoes the `SET ROLE`, so `RESET ROLE` covers
// the success path. The function's `SET search_path` pins name
// resolution for the whole call, restored on any exit.
extension_sql!(
    r#"
        CREATE FUNCTION cubelet._maintenance_attempt(p_index_relid
            oid, p_drift_threshold double precision, OUT reindexed
            boolean, OUT drift_fraction double precision, OUT gone
            boolean, OUT error text)
            LANGUAGE plpgsql
            SET search_path = pg_catalog, pg_temp
            AS $$
        DECLARE
            d record;
            v_schema name;
            v_index name;
            v_owner name;
        BEGIN
            reindexed := FALSE;
            gone := FALSE;
            error := NULL;
            drift_fraction := NULL;
            -- Resolves the CURRENT schema-qualified name AND the
            -- underlying table's CURRENT owner straight from the
            -- catalogs rather than `p_index_relid::regclass::text`
            -- (whose rendering depends on the CALLER's `search_path`,
            -- unqualified whenever the index's schema happens to be
            -- on it) or the `scheduled_by` column (which can go stale
            -- if ownership changes after scheduling) — `%I.%I`/`%I`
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
            SELECT
                *
            INTO
                d
            FROM
                cubelet.index_drift (p_index_relid::regclass);
            drift_fraction := d.drift_fraction;
            IF drift_fraction >= p_drift_threshold THEN
                EXECUTE pg_catalog.format('SET ROLE %I', v_owner);
                EXECUTE pg_catalog.format('REINDEX INDEX %I.%I',
                    v_schema, v_index);
                RESET ROLE;
                reindexed := TRUE;
            END IF;
        EXCEPTION
            WHEN OTHERS THEN
                error := SQLERRM;
        END;
        $$;

        REVOKE EXECUTE ON FUNCTION cubelet._maintenance_attempt (oid,
            double precision) FROM PUBLIC;
    "#,
    name = "pg_cubelet_maintenance_attempt",
    requires = [cubelet, "pg_cubelet_index_maintenance", index_drift],
);

/// Requires the caller to own `idx`'s table (or be a member of the
/// owner, or superuser): what `REINDEX` itself checks. Otherwise any
/// caller with `EXECUTE` (PUBLIC) could schedule someone else's index
/// for a worker REINDEX. `_maintenance_attempt`'s `SET ROLE` keeps
/// the REINDEX itself from running with the worker's privilege.
fn require_table_owner(
    idx: &PgRelation,
    func: &str,
) {
    let table_relid = pg::index_table(idx.oid());

    if !pg::owns_relation(table_relid, pg::current_user()) {
        errors::no_privilege(format!(
            "{func}: must own \"{}\"'s underlying table (or be \
             superuser) to schedule maintenance on it",
            idx.name()
        ))
        .hint("run it as the table's owner or a superuser")
        .raise();
    }
}

/// Implements `cubelet.schedule_maintenance`: upserts the schedule
/// and clears a park (the only way to retry one). Requires table
/// ownership (see [`require_table_owner`]); `scheduled_by` records
/// the caller.
pub(crate) fn schedule_maintenance(
    idx: PgRelation,
    drift_threshold: f64,
) {
    // 55000 for an index this build cannot read.
    let _ =
        require_native_index(&idx, "cubelet.schedule_maintenance");
    require_table_owner(&idx, "cubelet.schedule_maintenance");
    if !(drift_threshold > 0.0 && drift_threshold <= 1.0) {
        errors::invalid(format!(
            "cubelet.schedule_maintenance: drift_threshold must be \
             in the range (0, 1], got {drift_threshold}"
        ))
        .hint(
            "pass a drift_threshold between 0 (exclusive) and 1, \
             e.g. 0.2",
        )
        .raise();
    }
    Spi::run_with_args(
        r#"
            INSERT INTO cubelet.index_maintenance (index_relid,
                drift_threshold, scheduled_by)
            VALUES
                ($1::OID::REGCLASS, $2, CURRENT_USER::REGROLE)
            ON CONFLICT (index_relid) DO UPDATE SET drift_threshold =
                EXCLUDED.drift_threshold, scheduled_by =
                EXCLUDED.scheduled_by, queue_parked = FALSE,
                parked_reason = NULL, attempts = 0, last_error = NULL
        "#,
        &[idx.oid().into(), drift_threshold.into()],
    )
    .expect("pg_cubelet: schedule_maintenance upsert failed");
}

struct Candidate {
    index_relid: pg_sys::Oid,
    drift_threshold: f64,
}

fn candidates() -> Vec<Candidate> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        index_relid::OID AS index_relid,
                        drift_threshold
                    FROM cubelet.index_maintenance
                    WHERE
                        NOT queue_parked
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: maintenance candidate scan failed")
            .map(|row| Candidate {
                index_relid: row
                    .get_by_name::<pg_sys::Oid, _>("index_relid")
                    .expect(
                        "pg_cubelet: maintenance candidate \
                         index_relid query failed",
                    )
                    .expect(
                        "pg_cubelet: maintenance candidate \
                         index_relid unexpectedly NULL",
                    ),
                drift_threshold: row
                    .get_by_name::<f64, _>("drift_threshold")
                    .expect(
                        "pg_cubelet: maintenance candidate \
                         drift_threshold query failed",
                    )
                    .expect(
                        "pg_cubelet: maintenance candidate \
                         drift_threshold unexpectedly NULL",
                    ),
            })
            .collect()
    })
}

/// How one `_maintenance_attempt` call ended.
enum Attempt {
    /// The index was dropped since it was scheduled.
    Gone,
    /// The drift check or the REINDEX raised this message.
    Failed(String),
    /// Checked; `drift` is what `index_drift` reported.
    Checked { reindexed: bool, drift: f64 },
}

/// One `_maintenance_attempt`: REINDEXes once the drift reaches
/// `reindex_at`; `None` only checks.
fn attempt(
    index_relid: pg_sys::Oid,
    reindex_at: Option<f64>,
) -> Attempt {
    let drift_threshold = reindex_at.unwrap_or(f64::INFINITY);

    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet._maintenance_attempt($1, $2)
                "#,
                None,
                &[index_relid.into(), drift_threshold.into()],
            )
            .expect("pg_cubelet: _maintenance_attempt call failed");
        let row = rows.next().expect(
            "pg_cubelet: _maintenance_attempt unexpectedly returned \
             no rows",
        );
        let gone = row
            .get_by_name::<bool, _>("gone")
            .expect(
                "pg_cubelet: maintenance attempt gone query failed",
            )
            .expect("pg_cubelet: maintenance attempt gone is NULL");
        if gone {
            return Attempt::Gone;
        }
        let error = row.get_by_name::<String, _>("error").expect(
            "pg_cubelet: maintenance attempt error query failed",
        );
        if let Some(message) = error {
            return Attempt::Failed(message);
        }
        let drift =
            row.get_by_name::<f64, _>("drift_fraction").expect(
                "pg_cubelet: maintenance attempt drift query failed",
            );
        // `index_drift` always reports a fraction; if it ever does
        // not, only this index's schedule records it.
        let Some(drift) = drift else {
            return Attempt::Failed(
                "pg_cubelet: index_drift reported no drift_fraction"
                    .to_string(),
            );
        };
        Attempt::Checked {
            reindexed: row
                .get_by_name::<bool, _>("reindexed")
                .expect(
                    "pg_cubelet: maintenance attempt reindexed \
                     query failed",
                )
                .expect(
                    "pg_cubelet: maintenance attempt reindexed \
                     unexpectedly NULL",
                ),
            drift,
        }
    })
}

/// Whether another backend of this database may run a `REINDEX
/// CONCURRENTLY`: its statement says so, or it shows none
/// (`track_activities` off). Read fresh: a round's transaction may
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

/// Deletes a schedule whose index no longer exists (dropped between
/// `schedule_maintenance` and this round). Not while a `REINDEX
/// CONCURRENTLY` may run: it drops the index it copied before its
/// trigger moves the schedule (`super::carry`), in another
/// transaction, and a later round asks again.
fn purge_gone(index_relid: pg_sys::Oid) {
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
        warning!(
            "pg_cubelet: maintenance schedule for index oid \
             {index_relid} purged — the index no longer exists (if \
             a REINDEX CONCURRENTLY replaced it next to an index of \
             the same definition, the new one is unscheduled: \
             schedule it)"
        );
    }
}

/// Moves each schedule left on an invalid `<index>_ccold` to the
/// index that took its name: a `REINDEX CONCURRENTLY` that failed
/// after its swap keeps the schedule on the swapped-out original,
/// and dropping that would purge it. Only to the one valid,
/// unscheduled index of the same table and definition that has the
/// original name (a prefix of it, the name clipped, when long); with
/// none or several, it stays.
fn rekey_swapped_out() {
    Spi::connect_mut(|client| {
        let moved = client
            .update(
                r#"
                    WITH old AS (
                        SELECT
                            x.indexrelid,
                            x.indrelid,
                            x.indkey,
                            x.indclass,
                            x.indcollation,
                            x.indoption,
                            x.indexprs,
                            x.indpred,
                            c.relnamespace,
                            c.relam,
                            c.reloptions,
                            OCTET_LENGTH(c.relname) AS name_bytes,
                            SUBSTRING(
                                c.relname
                                FROM '^(.*)_ccold[0-9]{0,9}$'
                            ) AS base
                        FROM
                            cubelet.index_maintenance AS m
                        JOIN
                            pg_catalog.pg_index AS x
                            ON x.indexrelid = m.index_relid::OID
                        JOIN
                            pg_catalog.pg_class AS c
                            ON c.oid = x.indexrelid
                        WHERE
                            NOT x.indisvalid
                    ),
                    pair AS (
                        SELECT
                            o.indexrelid AS old_relid,
                            MIN(n.indexrelid) AS new_relid
                        FROM
                            old AS o
                        JOIN
                            pg_catalog.pg_index AS n
                            ON n.indrelid = o.indrelid
                        JOIN
                            pg_catalog.pg_class AS nc
                            ON nc.oid = n.indexrelid
                        WHERE
                            n.indisvalid
                            AND nc.relnamespace = o.relnamespace
                            AND STARTS_WITH(nc.relname, o.base)
                            -- Postgres clips a long name to fit
                            -- the suffix.
                            AND (
                                nc.relname = o.base
                                OR o.name_bytes >= 60
                            )
                            AND nc.relam = o.relam
                            AND n.indkey::TEXT = o.indkey::TEXT
                            AND n.indclass::TEXT = o.indclass::TEXT
                            AND n.indcollation::TEXT
                            = o.indcollation::TEXT
                            AND n.indoption::TEXT
                            = o.indoption::TEXT
                            AND nc.reloptions
                            IS NOT DISTINCT FROM o.reloptions
                            AND n.indexprs::TEXT
                            IS NOT DISTINCT FROM o.indexprs::TEXT
                            AND n.indpred::TEXT
                            IS NOT DISTINCT FROM o.indpred::TEXT
                            AND NOT EXISTS (
                                SELECT 1
                                FROM cubelet.index_maintenance
                                WHERE
                                    index_relid::OID = n.indexrelid
                            )
                        GROUP BY o.indexrelid
                        HAVING
                            COUNT(*) = 1
                    )
                    UPDATE cubelet.index_maintenance AS m
                    SET
                        index_relid = p.new_relid::REGCLASS
                    FROM pair AS p
                    WHERE
                        m.index_relid::OID = p.old_relid
                        AND NOT EXISTS (
                            SELECT 1
                            FROM pair AS q
                            WHERE
                                q.new_relid = p.new_relid
                                AND q.old_relid <> p.old_relid
                        )
                    RETURNING
                        p.old_relid::REGCLASS::TEXT,
                        p.new_relid::REGCLASS::TEXT
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: swapped-out schedule move failed");
        for row in moved {
            let name = |i| {
                row.get::<String>(i)
                    .expect("pg_cubelet: moved schedule name")
                    .expect("pg_cubelet: moved schedule name is NULL")
            };
            log!(
                "pg_cubelet: maintenance schedule moved from {} to \
                 {}, which replaced it in a failed REINDEX \
                 CONCURRENTLY",
                name(1),
                name(2)
            );
        }
    });
}

/// Records a failed attempt: increments `attempts`, sets
/// `last_error`, and — past `cubelet.maintenance_max_attempts`
/// consecutive failures — parks the schedule.
fn record_failure(
    index_relid: pg_sys::Oid,
    message: &str,
) {
    let attempts = Spi::get_one_with_args::<i32>(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = attempts + 1,
                last_error = $2,
                last_checked_at = NOW()
            WHERE
                index_relid::OID = $1::OID
            RETURNING attempts
        "#,
        &[index_relid.into(), message.into()],
    )
    .expect("pg_cubelet: maintenance failure record update failed")
    .expect(
        "pg_cubelet: maintenance failure record RETURNING attempts \
         unexpectedly NULL",
    );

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

/// A successful attempt (REINDEX or not): resets the failure count.
fn record_success(
    index_relid: pg_sys::Oid,
    reindexed: bool,
    drift: f64,
) {
    let drift = if reindexed {
        0.0
    } else {
        drift
    };
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 0,
                last_error = NULL,
                last_checked_at = NOW(),
                last_drift_fraction = $2,
                last_maintained_at = CASE WHEN $3 THEN NOW() ELSE
                    last_maintained_at END
            WHERE
                index_relid::OID = $1::OID
        "#,
        &[index_relid.into(), drift.into(), reindexed.into()],
    )
    .expect("pg_cubelet: maintenance success record update failed");
}

/// The valid pg_cubelet indexes without a schedule, each with its
/// file (`relfilenode`): those [`schedule_outgrown`] asks.
fn unscheduled() -> Vec<(pg_sys::Oid, pg_sys::Oid)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        c.oid AS index_relid,
                        c.relfilenode
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_am AS a
                        ON a.oid = c.relam
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    WHERE
                        a.amname = 'cubelet'
                        AND c.relkind = 'i'
                        -- Another session's temporary table is
                        -- not readable.
                        AND c.relpersistence <> 't'
                        -- No copy of a rebuild, unfinished or
                        -- dead.
                        AND x.indisvalid
                        AND NOT EXISTS (
                                SELECT 1
                                FROM cubelet.index_maintenance AS m
                                WHERE
                                    m.index_relid::OID = c.oid
                            )
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: unscheduled index listing failed")
            .map(|row| {
                let oid = |column: &str| {
                    row.get_by_name::<pg_sys::Oid, _>(column)
                        .expect(
                            "pg_cubelet: unscheduled index query \
                             failed",
                        )
                        .expect(
                            "pg_cubelet: unscheduled index column \
                             unexpectedly NULL",
                        )
                };

                (oid("index_relid"), oid("relfilenode"))
            })
            .collect()
    })
}

/// What `ask` reads of the pg_cubelet index `index_relid`. `None`
/// while a lock on it would make the read wait (a `REINDEX` holds
/// its to the end), or if it is gone: the next round asks again.
/// The rollback gives the lock back, so a round holds one at a
/// time, and an ERROR stays this index's.
fn asked<T>(
    index_relid: pg_sys::Oid,
    ask: impl FnOnce(Index) -> T + UnwindSafe,
) -> Result<Option<T>, guard::Caught> {
    const NO_LOCK: pg_sys::LOCKMODE =
        pg_sys::NoLock as pg_sys::LOCKMODE;

    guard::rolled_back_caught_unless(
        move || {
            if !pg::try_lock_relation(index_relid, ACCESS_SHARE) {
                return None;
            }

            OpenIndex::open(index_relid, NO_LOCK)
                .map(|open| ask(open.index()))
        },
        guard::Caught::ends_the_call,
    )
}

/// What [`schedule_outgrown`] found of an index last time.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// Nothing to ask while it keeps this file: it holds lists,
    /// which only a rebuild makes flat, or cannot be read.
    Settled(pg_sys::Oid),
    /// Its read failed for a reason that can pass: asked again,
    /// reported once.
    Failing,
}

thread_local! {
    /// The unscheduled indexes [`schedule_outgrown`] has an answer
    /// for: a round passes over those settled in their current file.
    static ASKED: RefCell<HashMap<pg_sys::Oid, Asked>> =
        RefCell::new(HashMap::new());
}

/// Whether to schedule `index_relid`, an unscheduled index in
/// `file`: flat, grown by inserts to twice its `small_n_threshold`,
/// and of a table that holds lists by its statistics
/// ([`FlatGrowth::schedules`]).
fn outgrown(
    index_relid: pg_sys::Oid,
    file: pg_sys::Oid,
) -> bool {
    let before =
        ASKED.with_borrow(|asked| asked.get(&index_relid).copied());
    if before == Some(Asked::Settled(file)) {
        return false;
    }
    let answer = |answer: Option<Asked>| {
        ASKED.with_borrow_mut(|asked| match answer {
            Some(answer) => asked.insert(index_relid, answer),
            None => asked.remove(&index_relid),
        });
    };

    match asked(index_relid, flat_growth) {
        // Busy or gone.
        Ok(None) => false,
        Ok(Some(None)) => {
            answer(Some(Asked::Settled(file)));

            false
        }
        Ok(Some(Some(growth))) => {
            answer(None);

            growth.schedules()
        }
        Err(caught) => {
            // Once for a streak of failures that can pass.
            if before != Some(Asked::Failing) || !caught.transient {
                let name = pg::relation_name(index_relid)
                    .map_or_else(
                        || format!("oid {index_relid}"),
                        |(schema, name)| format!("{schema}.{name}"),
                    );
                warning!(
                    "pg_cubelet: reading index {name} failed \
                     (SQLSTATE {}: {}), so the worker cannot tell \
                     whether it is a flat index to schedule; \
                     REINDEX it if the error stays",
                    guard::sqlstate(caught.code),
                    caught.message
                );
            }
            answer(Some(if caught.transient {
                Asked::Failing
            } else {
                Asked::Settled(file)
            }));

            false
        }
    }
}

/// Schedules each unscheduled flat index that inserts grew to twice
/// its `small_n_threshold`, where an insert first warns, if its
/// table holds lists by its statistics: at the default drift
/// threshold, in the name of the round's role. Built below its
/// threshold, its drift is past half by then: this round finds it
/// due. (One built of dead rows alone can be larger: it waits for
/// its drift.)
fn schedule_outgrown() {
    let unscheduled = unscheduled();
    ASKED.with_borrow_mut(|asked| {
        let listed: HashSet<_> =
            unscheduled.iter().map(|(index, _)| *index).collect();
        asked.retain(|index, _| listed.contains(index));
    });
    for (index_relid, file) in unscheduled {
        if !outgrown(index_relid, file) {
            continue;
        }
        if let Some(name) = schedule_by_worker(index_relid) {
            log!(
                "pg_cubelet: flat index {name} has grown to twice \
                 its small_n_threshold: scheduled for maintenance \
                 at the default drift threshold, as \
                 cubelet.schedule_maintenance would, which \
                 rebuilds it into lists once it is due"
            );
        }
    }
}

/// Schedules `index_relid` at the default drift threshold in the
/// current role's name, and returns its name. `None`, and no row,
/// for an index dropped or made invalid (a `DROP INDEX
/// CONCURRENTLY` under way) since the round listed it, or
/// scheduled meanwhile.
pub(crate) fn schedule_by_worker(
    index_relid: pg_sys::Oid
) -> Option<String> {
    Spi::get_one_with_args::<String>(
        r#"
            WITH scheduled AS (
                INSERT INTO cubelet.index_maintenance (
                    index_relid, scheduled_by)
                SELECT
                    x.indexrelid::REGCLASS,
                    $2::OID::REGROLE
                FROM
                    pg_catalog.pg_index AS x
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

/// Whether a round leaves `index_relid` as it is, whatever its
/// drift: a flat index it does not rebuild yet
/// ([`FlatGrowth::rebuilds`]), since a rebuild that leaves it flat
/// changes nothing; or one it cannot ask now, whose lock may be an
/// `ALTER INDEX` that keeps it flat: the next round asks again. Not
/// one whose read raises: its attempt says why.
fn rebuild_waits(index_relid: pg_sys::Oid) -> bool {
    match asked(index_relid, flat_growth) {
        Ok(Some(growth)) => {
            growth.is_some_and(|growth| !growth.rebuilds())
        }
        Ok(None) => true,
        Err(_) => false,
    }
}

/// One worker round; only [`rekey_swapped_out`] while
/// `cubelet.auto_maintain` is off.
/// Returns how many indexes were REINDEXed.
pub(crate) fn run_round() -> u32 {
    // Even with maintenance off: a schedule left on `_ccold` is
    // purged once that is dropped.
    rekey_swapped_out();
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return 0;
    }
    schedule_outgrown();
    let mut reindexed = 0u32;
    for c in candidates() {
        let reindex_at = (!rebuild_waits(c.index_relid))
            .then_some(c.drift_threshold);
        match attempt(c.index_relid, reindex_at) {
            Attempt::Gone => purge_gone(c.index_relid),
            Attempt::Failed(message) => {
                record_failure(c.index_relid, &message)
            }
            Attempt::Checked {
                reindexed: rebuilt,
                drift,
            } => {
                record_success(c.index_relid, rebuilt, drift);
                reindexed += u32::from(rebuilt);
            }
        }
    }

    reindexed
}

/// An index whose drift reached its threshold, for a `REINDEX
/// CONCURRENTLY` after the round commits (`super::concurrent`).
pub(crate) struct Due {
    index_relid: pg_sys::Oid,
    /// `schema.index`, quoted.
    qualified: String,
    /// The index's own name, which its leftover copies extend.
    name: String,
    /// The table's owner, as whom the rebuild runs.
    owner: pg_sys::Oid,
    table_relid: pg_sys::Oid,
    relam: pg_sys::Oid,
    /// The table's invalid indexes before the rebuild: none of them
    /// is its leftover.
    invalid_before: Vec<pg_sys::Oid>,
}

impl Due {
    pub(crate) fn owner(&self) -> pg_sys::Oid {
        self.owner
    }

    pub(crate) fn statement(&self) -> String {
        format!("REINDEX INDEX CONCURRENTLY {}", self.qualified)
    }
}

/// Reads what [`Due`] needs of `index_relid`; `None` if it is gone.
fn due(index_relid: pg_sys::Oid) -> Option<Due> {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        pg_catalog.format(
                            '%I.%I', n.nspname, c.relname
                        ) AS qualified,
                        c.relname::TEXT AS name,
                        t.relowner AS owner,
                        x.indrelid AS table_relid,
                        c.relam,
                        ARRAY (
                            SELECT i.indexrelid
                            FROM pg_catalog.pg_index AS i
                            WHERE
                                i.indrelid = x.indrelid
                                AND NOT i.indisvalid
                        ) AS invalid_before
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_namespace AS n
                        ON n.oid = c.relnamespace
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    JOIN
                        pg_catalog.pg_class AS t
                        ON t.oid = x.indrelid
                    WHERE
                        c.oid = $1
                "#,
                None,
                &[index_relid.into()],
            )
            .expect("pg_cubelet: due index lookup failed")
            .next()?;
        let get = |name: &str| -> pg_sys::Oid {
            row.get_by_name(name)
                .expect("pg_cubelet: due index column")
                .expect("pg_cubelet: due index column is NULL")
        };
        Some(Due {
            index_relid,
            owner: get("owner"),
            table_relid: get("table_relid"),
            relam: get("relam"),
            qualified: row
                .get_by_name("qualified")
                .expect("pg_cubelet: due index name")
                .expect("pg_cubelet: due index name is NULL"),
            name: row
                .get_by_name("name")
                .expect("pg_cubelet: due index name")
                .expect("pg_cubelet: due index name is NULL"),
            invalid_before: row
                .get_by_name("invalid_before")
                .expect("pg_cubelet: due index invalid indexes")
                .expect("pg_cubelet: invalid indexes are NULL"),
        })
    })
}

/// [`run_round`] for `cubelet.maintain_concurrently`: records the
/// checks that found nothing due and returns the indexes due, which
/// [`settle`] records after their rebuild.
pub(crate) fn due_round() -> Vec<Due> {
    rekey_swapped_out();
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }
    schedule_outgrown();
    let mut due_now = Vec::new();
    for c in candidates() {
        match attempt(c.index_relid, None) {
            Attempt::Gone => purge_gone(c.index_relid),
            Attempt::Failed(message) => {
                record_failure(c.index_relid, &message)
            }
            Attempt::Checked { drift, .. }
                if drift < c.drift_threshold
                    || rebuild_waits(c.index_relid) =>
            {
                record_success(c.index_relid, false, drift)
            }
            Attempt::Checked { .. } => match due(c.index_relid) {
                Some(d) => due_now.push(d),
                None => purge_gone(c.index_relid),
            },
        }
    }

    due_now
}

/// `DROP INDEX CONCURRENTLY` for each copy a failed rebuild of
/// `due` left behind: an invalid `<index>_ccnew` (unfinished) or
/// `_ccold` (swapped out) of its exact definition that was not
/// there before. A user's own concurrent build is never one.
pub(crate) fn leftovers(due: &Due) -> Vec<String> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        pg_catalog.format(
                            '%I.%I', ln.nspname, lc.relname
                        )
                    FROM
                        pg_catalog.pg_index AS n
                    JOIN
                        pg_catalog.pg_class AS nc
                        ON nc.oid = n.indexrelid
                    JOIN
                        pg_catalog.pg_index AS l
                        ON l.indrelid = n.indrelid
                        AND l.indexrelid <> n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS lc
                        ON lc.oid = l.indexrelid
                    JOIN
                        pg_catalog.pg_namespace AS ln
                        ON ln.oid = lc.relnamespace
                    CROSS JOIN LATERAL (
                        SELECT
                            SUBSTRING(
                                lc.relname
                                FROM '^(.*)_cc(new|old)[0-9]{0,9}$'
                            ) AS base
                    ) AS b
                    WHERE
                        n.indexrelid = pg_catalog.to_regclass($1)
                        AND n.indrelid = $2
                        AND NOT l.indisvalid
                        AND l.indexrelid <> ALL ($3)
                        AND STARTS_WITH($4, b.base)
                        -- Postgres clips a long name to fit the
                        -- suffix.
                        AND (
                            b.base = $4
                            OR OCTET_LENGTH(lc.relname) >= 60
                        )
                        AND lc.relam = nc.relam
                        AND l.indkey::TEXT = n.indkey::TEXT
                        AND l.indclass::TEXT = n.indclass::TEXT
                        AND l.indcollation::TEXT
                        = n.indcollation::TEXT
                        AND l.indoption::TEXT = n.indoption::TEXT
                        AND lc.reloptions
                        IS NOT DISTINCT FROM nc.reloptions
                        AND l.indexprs::TEXT
                        IS NOT DISTINCT FROM n.indexprs::TEXT
                        AND l.indpred::TEXT
                        IS NOT DISTINCT FROM n.indpred::TEXT
                "#,
                None,
                &[
                    due.qualified.as_str().into(),
                    due.table_relid.into(),
                    due.invalid_before.clone().into(),
                    due.name.as_str().into(),
                ],
            )
            .expect("pg_cubelet: rebuild leftover lookup failed")
            .filter_map(|row| {
                row.get::<String>(1)
                    .expect("pg_cubelet: rebuild leftover name")
            })
            .map(|name| format!("DROP INDEX CONCURRENTLY {name}"))
            .collect()
    })
}

/// A dead copy of a scheduled index, which [`dead_copies`] found.
pub(crate) struct DeadCopy {
    /// `schema.index`, quoted.
    qualified: String,
    /// The table's owner, as whom the drop runs.
    owner: pg_sys::Oid,
    table: pg_sys::Oid,
}

impl DeadCopy {
    pub(crate) fn owner(&self) -> pg_sys::Oid {
        self.owner
    }

    pub(crate) fn table(&self) -> pg_sys::Oid {
        self.table
    }

    /// `IF EXISTS`: a client may drop it first.
    pub(crate) fn statement(&self) -> String {
        format!(
            "DROP INDEX CONCURRENTLY IF EXISTS {}",
            self.qualified
        )
    }
}

/// The dead copies of the scheduled indexes: each invalid
/// `<index>_ccnew` or `_ccold` of a valid scheduled index's exact
/// definition, itself unscheduled. A rebuild a shutdown cut short
/// leaves one, as does anyone's failed `REINDEX CONCURRENTLY`;
/// Postgres's docs say to drop it. Skips a table with an index
/// build running, which may be the copy's own. Empty while
/// `cubelet.auto_maintain` is off.
pub(crate) fn dead_copies() -> Vec<DeadCopy> {
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }

    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        pg_catalog.format(
                            '%I.%I', ln.nspname, lc.relname
                        ) AS qualified,
                        t.relowner AS owner,
                        n.indrelid AS table_relid
                    FROM
                        cubelet.index_maintenance AS m
                    JOIN
                        pg_catalog.pg_index AS n
                        ON n.indexrelid = m.index_relid::OID
                    JOIN
                        pg_catalog.pg_class AS nc
                        ON nc.oid = n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS t
                        ON t.oid = n.indrelid
                    JOIN
                        pg_catalog.pg_index AS l
                        ON l.indrelid = n.indrelid
                        AND l.indexrelid <> n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS lc
                        ON lc.oid = l.indexrelid
                    JOIN
                        pg_catalog.pg_namespace AS ln
                        ON ln.oid = lc.relnamespace
                    CROSS JOIN LATERAL (
                        SELECT
                            SUBSTRING(
                                lc.relname
                                FROM '^(.*)_cc(new|old)[0-9]{0,9}$'
                            ) AS base
                    ) AS b
                    WHERE
                        n.indisvalid
                        AND NOT l.indisvalid
                        AND STARTS_WITH(nc.relname, b.base)
                        -- Postgres clips a long name to fit the
                        -- suffix.
                        AND (
                            b.base = nc.relname
                            OR OCTET_LENGTH(lc.relname) >= 60
                        )
                        AND lc.relam = nc.relam
                        AND l.indkey::TEXT = n.indkey::TEXT
                        AND l.indclass::TEXT = n.indclass::TEXT
                        AND l.indcollation::TEXT
                        = n.indcollation::TEXT
                        AND l.indoption::TEXT = n.indoption::TEXT
                        AND lc.reloptions
                        IS NOT DISTINCT FROM nc.reloptions
                        AND l.indexprs::TEXT
                        IS NOT DISTINCT FROM n.indexprs::TEXT
                        AND l.indpred::TEXT
                        IS NOT DISTINCT FROM n.indpred::TEXT
                        AND NOT EXISTS (
                            SELECT 1
                            FROM cubelet.index_maintenance
                            WHERE
                                index_relid::OID = l.indexrelid
                        )
                        -- A build in progress may be the copy's: a
                        -- REINDEX TABLE reports the TOAST table
                        -- once past its indexes.
                        AND NOT EXISTS (
                            SELECT 1
                            FROM
                                pg_catalog
                                .pg_stat_progress_create_index AS p
                            JOIN
                                pg_catalog.pg_database AS d
                                ON d.oid = p.datid
                            WHERE
                                d.datname
                                = pg_catalog.current_database()
                                AND p.relid IN (
                                    n.indrelid, t.reltoastrelid
                                )
                        )
                    ORDER BY ln.nspname, lc.relname
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: dead copy lookup failed")
            .map(|row| DeadCopy {
                qualified: row
                    .get_by_name("qualified")
                    .expect("pg_cubelet: dead copy name")
                    .expect("pg_cubelet: dead copy name NULL"),
                owner: row
                    .get_by_name("owner")
                    .expect("pg_cubelet: dead copy owner")
                    .expect("pg_cubelet: dead copy owner NULL"),
                table: row
                    .get_by_name("table_relid")
                    .expect("pg_cubelet: dead copy table")
                    .expect("pg_cubelet: dead copy table NULL"),
            })
            .collect()
    })
}

/// Records how `due`'s rebuild ended (`failure`: its message). A
/// rebuild that swapped the copy in moves the schedule to it, unless
/// the REINDEX trigger already did (`super::carry`).
pub(crate) fn settle(
    due: &Due,
    failure: Option<&str>,
) {
    let current = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT pg_catalog.to_regclass($1)::OID",
        &[due.qualified.as_str().into()],
    )
    .expect("pg_cubelet: rebuilt index lookup failed")
    .unwrap_or(due.index_relid);
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                index_relid = $2::OID::REGCLASS
            WHERE
                index_relid::OID = $1
                AND NOT EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_class
                    WHERE
                        oid = $1
                )
                AND NOT EXISTS (
                    SELECT 1
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid::OID = $2
                )
                -- The copy, not a stranger that took its name.
                AND EXISTS (
                    SELECT 1
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    WHERE
                        c.oid = $2
                        AND x.indrelid = $3
                        AND c.relam = $4
                )
        "#,
        &[
            due.index_relid.into(),
            current.into(),
            due.table_relid.into(),
            due.relam.into(),
        ],
    )
    .expect("pg_cubelet: rebuilt schedule move failed");
    // Unscheduled meanwhile: nothing to record.
    let Some(keyed) = Spi::get_one_with_args::<pg_sys::Oid>(
        r#"
            SELECT (
                SELECT index_relid::OID
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID IN ($1, $2)
                ORDER BY index_relid::OID = $2 DESC
                LIMIT 1
            )
        "#,
        &[due.index_relid.into(), current.into()],
    )
    .expect("pg_cubelet: rebuilt schedule lookup failed") else {
        return;
    };

    match failure {
        None => record_success(keyed, true, 0.0),
        Some(message) => record_failure(keyed, message),
    }
}

/// One `cubelet.maintenance_status()` row.
pub(crate) struct MaintenanceStatusRow {
    pub(crate) index_name: String,
    pub(crate) drift_threshold: f64,
    pub(crate) inserted_since_build: Option<i64>,
    pub(crate) total: Option<i64>,
    pub(crate) drift_fraction: Option<f64>,
    pub(crate) queue_parked: bool,
    pub(crate) last_error: Option<String>,
    pub(crate) last_maintained_at: Option<TimestampWithTimeZone>,
}

struct ScheduleRow {
    index_relid: pg_sys::Oid,
    drift_threshold: f64,
    queue_parked: bool,
    last_error: Option<String>,
    last_maintained_at: Option<TimestampWithTimeZone>,
}

/// Implements `cubelet.maintenance_status`: one row per schedule with
/// a fresh drift read (the table holds a handful of rows). A dropped
/// index shows `'<dropped:OID>'` and `NULL` drift, never an error.
pub(crate) fn maintenance_status() -> Vec<MaintenanceStatusRow> {
    let rows: Vec<ScheduleRow> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        index_relid::OID AS index_relid,
                        drift_threshold,
                        queue_parked,
                        last_error,
                        last_maintained_at
                    FROM cubelet.index_maintenance
                    ORDER BY index_relid::OID
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: maintenance_status scan failed")
            .map(|row| ScheduleRow {
                index_relid: row
                    .get_by_name::<pg_sys::Oid, _>("index_relid")
                    .expect(
                        "pg_cubelet: maintenance_status index_relid \
                         query failed",
                    )
                    .expect(
                        "pg_cubelet: maintenance_status index_relid \
                         unexpectedly NULL",
                    ),
                drift_threshold: row
                    .get_by_name::<f64, _>("drift_threshold")
                    .expect(
                        "pg_cubelet: maintenance_status \
                         drift_threshold query failed",
                    )
                    .expect(
                        "pg_cubelet: maintenance_status \
                         drift_threshold unexpectedly NULL",
                    ),
                queue_parked: row
                    .get_by_name::<bool, _>("queue_parked")
                    .expect(
                        "pg_cubelet: maintenance_status \
                         queue_parked query failed",
                    )
                    .expect(
                        "pg_cubelet: maintenance_status \
                         queue_parked unexpectedly NULL",
                    ),
                last_error: row
                    .get_by_name::<String, _>("last_error")
                    .expect(
                        "pg_cubelet: maintenance_status last_error \
                         query failed",
                    ),
                last_maintained_at: row
                    .get_by_name::<TimestampWithTimeZone, _>(
                        "last_maintained_at",
                    )
                    .expect(
                        "pg_cubelet: maintenance_status \
                         last_maintained_at query failed",
                    ),
            })
            .collect()
    });

    rows.into_iter()
        .map(|r| {
            let (index_name, drift) = live_drift(r.index_relid);
            MaintenanceStatusRow {
                index_name,
                drift_threshold: r.drift_threshold,
                inserted_since_build: drift.map(|d| d.inserted),
                total: drift.map(|d| d.total),
                drift_fraction: drift.map(|d| d.fraction),
                queue_parked: r.queue_parked,
                last_error: r.last_error,
                last_maintained_at: r.last_maintained_at,
            }
        })
        .collect()
}

/// `(index_name, drift)` for `index_relid` — `drift = None` (and a
/// `'<dropped:OID>'` name) if it no longer resolves, and `None` for
/// an index this build cannot read, so one such index leaves the
/// other rows and its own `last_error` readable.
fn live_drift(index_relid: pg_sys::Oid) -> (String, Option<Drift>) {
    let exists = Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM pg_catalog.pg_class
                WHERE
                    oid = $1::OID
            )
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: maintenance_status existence query failed")
    .expect("pg_cubelet: EXISTS unexpectedly NULL");
    if !exists {
        return (format!("<dropped:{index_relid}>"), None);
    }
    let Some(open) = OpenIndex::open(index_relid, ACCESS_SHARE)
    else {
        return (format!("<dropped:{index_relid}>"), None);
    };
    let index = open.index();
    if !metapage::describe_format(metapage::peek(index)).1 {
        return (index.name(), None);
    }
    let meta = metapage::read(index);

    (index.name(), Some(compute_drift(index, &meta)))
}
