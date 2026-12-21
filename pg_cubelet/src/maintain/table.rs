//! `cubelet.index_maintenance` and `_maintenance_attempt`: the
//! schedule's DDL and the reads and writes a round makes of it.

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use super::outgrown::FlatVerdict;
use crate::pg;

extension_sql!(
    r#"
        CREATE TABLE cubelet.index_maintenance (
            index_relid REGCLASS PRIMARY KEY,
            -- `cubelet.index_fit`'s growth to rebuild at.
            growth_threshold DOUBLE PRECISION NOT NULL DEFAULT 2.5
                CHECK (growth_threshold > 1),
            -- The rise of its mean_residual over the baseline to
            -- rebuild at.
            misfit_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.03
                CHECK (misfit_threshold > 0),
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
            created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT
                NOW(),
            -- The index file (`relfilenode`) the baseline was read
            -- from, and its mean_residual: the first read of a file
            -- (a build or rebuild) sets both.
            baseline_file OID,
            baseline_residual DOUBLE PRECISION,
            -- `inserted_since_build` at the last read of the lists,
            -- NULL until one.
            measured_at_inserted BIGINT,
            -- What that read found.
            last_growth DOUBLE PRECISION,
            last_misfit DOUBLE PRECISION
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

// The measurement and the REINDEX inside one plpgsql `EXCEPTION`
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
            -- Whether to REINDEX an index found due.
            p_rebuild boolean,
            -- A flat index's verdict (`maintain`, "Flat indexes"),
            -- NULL for one the thresholds decide.
            p_flat_due boolean,
            OUT due boolean,
            OUT reindexed boolean,
            OUT drift_fraction double precision,
            OUT inserted bigint,
            OUT measured boolean,
            OUT index_file oid,
            OUT mean_residual double precision,
            OUT growth double precision,
            OUT misfit double precision,
            OUT gone boolean,
            OUT error text)
            LANGUAGE plpgsql
            SET search_path = pg_catalog, pg_temp
            AS $$
        DECLARE
            d record;
            f record;
            m record;
            v_schema name;
            v_index name;
            v_owner name;
            v_file oid;
        BEGIN
            due := FALSE;
            reindexed := FALSE;
            measured := FALSE;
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
                pg_catalog.pg_get_userbyid(t.relowner),
                c.relfilenode
            INTO
                v_schema,
                v_index,
                v_owner,
                index_file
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
            inserted := d.inserted_since_build;
            SELECT
                s.growth_threshold,
                s.misfit_threshold,
                s.baseline_file,
                s.baseline_residual,
                s.measured_at_inserted,
                s.last_growth,
                s.last_misfit
            INTO
                m
            FROM
                cubelet.index_maintenance s
            WHERE
                s.index_relid::oid = p_index_relid;
            -- The last read of this file stands until one reads
            -- again, so a failed rebuild is tried again; another
            -- file's says nothing.
            IF m.baseline_file = index_file THEN
                growth := m.last_growth;
                misfit := m.last_misfit;
            END IF;
            IF p_flat_due IS NOT NULL THEN
                due := p_flat_due;
            ELSIF m.growth_threshold = 'infinity'
                AND m.misfit_threshold = 'infinity'
            THEN
                -- Both triggers off: no read could make it due.
                NULL;
            ELSE
                -- Every list page is read: on a new file, and once
                -- inserts moved a fiftieth of the build's rows since
                -- the last read.
                IF m.baseline_file IS DISTINCT FROM index_file
                    OR m.baseline_residual IS NULL
                    OR m.measured_at_inserted IS NULL
                    OR inserted - m.measured_at_inserted >=
                        GREATEST(1, (d.total - inserted) / 50)
                THEN
                    SELECT
                        *
                    INTO
                        f
                    FROM
                        cubelet.index_fit (p_index_relid::regclass);
                    -- A rebuild that swapped the file in meanwhile
                    -- leaves this read to the next round.
                    SELECT
                        c.relfilenode
                    INTO
                        v_file
                    FROM
                        pg_catalog.pg_class c
                    WHERE
                        c.oid = p_index_relid;
                    -- No mean is no read: a flat index, which
                    -- `p_flat_due` passed over, keeps no baseline.
                    IF v_file = index_file
                        AND f.mean_residual IS NOT NULL
                    THEN
                        measured := TRUE;
                        mean_residual := f.mean_residual;
                        growth := f.growth;
                        -- None on a new file, whose baseline this
                        -- read is, and from a baseline of 0: every
                        -- record on its centroid, as a rebuild of
                        -- those rows leaves them again; growth
                        -- decides there.
                        misfit := CASE
                            WHEN m.baseline_file = index_file
                                AND m.baseline_residual > 0
                                THEN f.mean_residual /
                                    m.baseline_residual - 1
                        END;
                    END IF;
                END IF;
                due := COALESCE(growth >= m.growth_threshold, FALSE)
                    OR COALESCE(misfit >= m.misfit_threshold, FALSE);
            END IF;
            IF due AND p_rebuild THEN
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
            boolean, boolean) FROM PUBLIC;
    "#,
    name = "pg_cubelet_maintenance_attempt",
    requires = [
        cubelet,
        "pg_cubelet_index_maintenance",
        index_drift,
        index_fit
    ],
);

/// The schedules a round attempts: every one not parked.
pub(super) fn candidates() -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT index_relid::OID AS index_relid
                    FROM cubelet.index_maintenance
                    WHERE
                        NOT queue_parked
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: maintenance candidate scan failed")
            .map(|row| crate::spi::col(&row, "index_relid"))
            .collect()
    })
}

/// What an attempt knows of a clustered index's lists, for
/// [`record_success`].
pub(super) enum Measured {
    /// Nothing: a rebuild's record, which clears the last read.
    Nothing,
    /// No read this time: the last one's growth and misfit stand.
    Standing {
        growth: Option<f64>,
        misfit: Option<f64>,
    },
    /// A read of every list page of `file`, `inserted` rows after
    /// its build: a new file's first one is its baseline.
    Read {
        file: pg_sys::Oid,
        inserted: i64,
        mean_residual: f64,
        growth: Option<f64>,
        misfit: Option<f64>,
    },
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

/// How one `_maintenance_attempt` call ended.
pub(super) enum Attempt {
    /// The index was dropped since it was scheduled.
    Gone,
    /// The check or the REINDEX raised this message.
    Failed(String),
    /// Checked, with what it read.
    Checked {
        outcome: Outcome,
        drift: f64,
        measured: Measured,
    },
}

/// One `_maintenance_attempt`: measures `index_relid` and finds it
/// due once a threshold is reached, or as `flat` says of a flat
/// index; REINDEXes it then if `rebuild`.
pub(super) fn attempt(
    index_relid: pg_sys::Oid,
    rebuild: bool,
    flat: FlatVerdict,
) -> Attempt {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet._maintenance_attempt($1, $2, $3)
                "#,
                None,
                &[
                    index_relid.into(),
                    rebuild.into(),
                    flat.flat_due().into(),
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
        let outcome = match (
            crate::spi::col::<bool>(&row, "due"),
            crate::spi::col::<bool>(&row, "reindexed"),
        ) {
            (_, true) => Outcome::Rebuilt,
            (true, false) => Outcome::Due,
            (false, false) => Outcome::NotDue,
        };
        let growth = crate::spi::opt(&row, "growth");
        let misfit = crate::spi::opt(&row, "misfit");
        // A read reports its file, its count and its mean.
        let read = (
            crate::spi::col::<bool>(&row, "measured"),
            crate::spi::opt(&row, "index_file"),
            crate::spi::opt(&row, "inserted"),
            crate::spi::opt(&row, "mean_residual"),
        );
        let measured = match read {
            (
                true,
                Some(file),
                Some(inserted),
                Some(mean_residual),
            ) => Measured::Read {
                file,
                inserted,
                mean_residual,
                growth,
                misfit,
            },
            _ => Measured::Standing { growth, misfit },
        };

        Attempt::Checked {
            outcome,
            drift,
            measured,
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

/// A successful attempt (REINDEX or not): resets the failure count
/// and keeps what it `measured`. A list read of a new file is its
/// baseline; a rebuild clears the last read, so the next round
/// reads the new file.
pub(super) fn record_success(
    index_relid: pg_sys::Oid,
    reindexed: bool,
    drift: f64,
    measured: &Measured,
) {
    let drift = if reindexed {
        0.0
    } else {
        drift
    };
    let (growth, misfit) = match *measured {
        Measured::Nothing => (None, None),
        Measured::Standing { growth, misfit }
        | Measured::Read { growth, misfit, .. } => (growth, misfit),
    };
    let (read, file, mean_residual, inserted) = match *measured {
        Measured::Read {
            file,
            inserted,
            mean_residual,
            ..
        } => (true, Some(file), Some(mean_residual), Some(inserted)),
        _ => (false, None, None, None),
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
                    ELSE last_maintained_at END,
                last_growth = CASE WHEN $3 THEN NULL ELSE $4 END,
                last_misfit = CASE WHEN $3 THEN NULL ELSE $5 END,
                -- Each sees the row as it was.
                -- A new file's first read, or one with no baseline
                -- yet, sets it.
                baseline_file = CASE
                    WHEN $6 AND NOT $3
                        AND (
                            baseline_file IS DISTINCT FROM $7
                            OR baseline_residual IS NULL
                        )
                        THEN $7
                    ELSE baseline_file
                END,
                baseline_residual = CASE
                    WHEN $6 AND NOT $3
                        AND (
                            baseline_file IS DISTINCT FROM $7
                            OR baseline_residual IS NULL
                        )
                        THEN $8
                    ELSE baseline_residual
                END,
                measured_at_inserted = CASE
                    WHEN $3 THEN NULL
                    WHEN $6 THEN $9
                    ELSE measured_at_inserted
                END
            WHERE
                index_relid::OID = $1::OID
        "#,
        &[
            index_relid.into(),
            drift.into(),
            reindexed.into(),
            growth.into(),
            misfit.into(),
            read.into(),
            file.into(),
            mean_residual.into(),
            inserted.into(),
        ],
    )
    .expect("pg_cubelet: maintenance success record update failed");
}

/// Schedules `index_relid` at the default thresholds in the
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
