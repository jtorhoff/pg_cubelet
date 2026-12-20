//! `cubelet.index_maintenance` and `_maintenance_attempt`: the
//! schedule's DDL and the reads and writes a round makes of it.

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use crate::pg;

extension_sql!(
    r#"
        CREATE TABLE cubelet.index_maintenance (
            index_relid REGCLASS PRIMARY KEY,
            drift_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.2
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
            scheduled_by REGROLE NOT NULL,
            queue_parked BOOLEAN NOT NULL DEFAULT FALSE,
            parked_reason TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            last_checked_at TIMESTAMP WITH TIME ZONE,
            last_maintained_at TIMESTAMP WITH TIME ZONE,
            last_drift_fraction DOUBLE PRECISION,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
        );

        REVOKE ALL ON cubelet.index_maintenance FROM PUBLIC;

        -- State (an operator's standing maintenance policy per
        -- index): dumped.
        SELECT pg_catalog.pg_extension_config_dump(
            'cubelet.index_maintenance', '');
    "#,
    name = "pg_cubelet_index_maintenance",
    requires = [cubelet],
);

// The drift read and the REINDEX inside one plpgsql `EXCEPTION`
// block (`maintain` module docs). The function runs as the worker,
// so no per-index grant is needed; only the REINDEX runs as the
// table's current owner (`SET ROLE`, resolved each attempt), so
// Postgres's own ownership check applies instead of the worker's
// superuser.
// A failure's rollback undoes the `SET ROLE`, so `RESET ROLE` covers
// the success path. The function's `SET search_path` pins name
// resolution for the whole call, restored on any exit.
extension_sql!(
    r#"
        CREATE FUNCTION cubelet._maintenance_attempt(
            p_index_relid oid,
            p_drift_threshold double precision,
            OUT reindexed boolean,
            OUT drift_fraction double precision,
            OUT gone boolean,
            OUT error text)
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

pub(super) struct Candidate {
    pub(super) index_relid: pg_sys::Oid,
    pub(super) drift_threshold: f64,
}

pub(super) fn candidates() -> Vec<Candidate> {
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
                index_relid: crate::spi::col(&row, "index_relid"),
                drift_threshold: crate::spi::col(
                    &row,
                    "drift_threshold",
                ),
            })
            .collect()
    })
}

/// How one `_maintenance_attempt` call ended.
pub(super) enum Attempt {
    /// The index was dropped since it was scheduled.
    Gone,
    /// The drift check or the REINDEX raised this message.
    Failed(String),
    /// Checked; `drift` is what `index_drift` reported.
    Checked { reindexed: bool, drift: f64 },
}

/// One `_maintenance_attempt`: REINDEXes once the drift reaches
/// `reindex_at`; `None` only checks.
pub(super) fn attempt(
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
        let gone = crate::spi::col::<bool>(&row, "gone");
        if gone {
            return Attempt::Gone;
        }
        let error = crate::spi::opt::<String>(&row, "error");
        if let Some(message) = error {
            return Attempt::Failed(message);
        }
        let drift = crate::spi::opt::<f64>(&row, "drift_fraction");
        // `index_drift` always reports a fraction; if it ever does
        // not, only this index's schedule records it.
        let Some(drift) = drift else {
            return Attempt::Failed(
                "pg_cubelet: index_drift reported no drift_fraction"
                    .to_string(),
            );
        };
        Attempt::Checked {
            reindexed: crate::spi::col(&row, "reindexed"),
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
pub(super) fn purge_gone(index_relid: pg_sys::Oid) {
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

/// Records a failed attempt: increments `attempts`, sets
/// `last_error`, and — past `cubelet.maintenance_max_attempts`
/// consecutive failures — parks the schedule.
pub(super) fn record_failure(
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
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 0,
                last_error = NULL,
                last_checked_at = NOW(),
                last_drift_fraction = $2,
                last_maintained_at = CASE WHEN $3 THEN NOW()
                    ELSE last_maintained_at END
            WHERE
                index_relid::OID = $1::OID
        "#,
        &[index_relid.into(), drift.into(), reindexed.into()],
    )
    .expect("pg_cubelet: maintenance success record update failed");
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
