//! Worker-driven maintenance: a drift metric and an opt-in,
//! threshold-gated `REINDEX INDEX` (blocking; CIC/RIC stays rejected,
//! see `engine::vacuum`).
//!
//! ## Schedule
//! `cubelet.index_maintenance` is keyed by the index oid; the worker
//! calls [`run_round`] once per round.
//!
//! ## Drift
//! [`index_drift`] works on any pg_cubelet index:
//! `inserted_since_build / (total_vectors + inserted_since_build)`,
//! the counter read fresh (`metapage::read_inserted_count_fresh`:
//! inserts never invalidate the cached metapage).
//!
//! The counter can overcount (an aborted insert's bump survives, see
//! `engine::insert`). That errs towards maintaining sooner, and the
//! REINDEX it triggers resets it, so no separate recount is kept.
//!
//! ## Failure handling
//! Each attempt runs in `cubelet._maintenance_attempt`, whose
//! plpgsql `EXCEPTION` block is a subtransaction: a Rust-level
//! `PgTryBuilder` catch would leave the round's transaction unusable
//! for its own bookkeeping (see `error_of` in `tests/support.rs`).
//! `cubelet.maintenance_max_attempts` consecutive failures park the
//! schedule; `schedule_maintenance` again unparks it. A schedule
//! whose index is gone is purged with a WARNING.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{PgRelation, prelude::*, spi::Spi};

use crate::{
    engine::buffer::{Index, OpenIndex},
    pg,
};

/// 42809: `idx` is not a pg_cubelet access-method index.
fn not_am_index(message: String) -> ! {
    errors::SqlError::new(
        PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
        message,
    )
    .hint("CREATE INDEX ... USING cubelet first")
    .raise()
}

use crate::{errors, guard, engine::metapage};

extension_sql!(
    r#"
        CREATE TABLE cubelet.index_maintenance (
            index_relid regclass PRIMARY KEY,
            drift_threshold double precision NOT NULL DEFAULT 0.2
                CHECK (drift_threshold > 0 AND drift_threshold <= 1),
            -- The role `cubelet.schedule_maintenance` verified as
            -- owning (or being superuser over) the index's table at
            -- scheduling time — an audit trail for who authorized
            -- this policy, independent of `_maintenance_attempt`'s
            -- own choice of which identity actually runs the REINDEX
            -- (see that function's rustdoc: it re-resolves the
            -- CURRENT table owner fresh, every round, rather than
            -- trusting this column not to have gone stale).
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

const ACCESS_SHARE: pg_sys::LOCKMODE =
    pg_sys::AccessShareLock as pg_sys::LOCKMODE;

/// `idx` under `AccessShareLock`; errors naming `func` unless it is a
/// pg_cubelet index, rather than silently doing nothing.
fn open_native(
    idx: &PgRelation,
    func: &str,
) -> OpenIndex {
    idx.is_index()
        .then(|| OpenIndex::open(idx.oid(), ACCESS_SHARE))
        .flatten()
        .unwrap_or_else(|| {
            not_am_index(format!(
                "{func}: \"{}\" is not a pg_cubelet access-method \
                 index",
                idx.name()
            ))
        })
}

/// [`open_native`] and the metapage, warning if the index is offline.
fn require_native_index(
    idx: &PgRelation,
    func: &'static str,
) -> (OpenIndex, metapage::MetaPage) {
    let open = open_native(idx, func);
    let meta = metapage::read(open.index());
    warn_if_offline(open.index(), &meta, func);
    (open, meta)
}

/// An offline index (older format) still gets answers, with a
/// WARNING; once per backend, index and `site`, since the worker asks
/// every round.
fn warn_if_offline(
    index: Index,
    meta: &metapage::MetaPage,
    site: &'static str,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<(u32, &'static str)>> =
            RefCell::new(HashSet::new());
    }
    if meta.needs_reindex()
        && WARNED.with_borrow_mut(|w| {
            w.insert((index.oid().to_u32(), site))
        })
    {
        metapage::warn_old_format(index, meta.stored());
    }
}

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

/// Requires `SELECT` on `idx`'s table: these readers compute from the
/// index pages, outside the executor's ACL check, and would otherwise
/// leak the table's approximate row count to any caller.
fn require_readable(
    idx: &PgRelation,
    func: &str,
) {
    let table_relid = pg::index_table(idx.oid());
    let Some(readable) =
        crate::catalog::has_select_privilege(table_relid)
    else {
        errors::SqlError::new(
            PgSqlErrorCode::ERRCODE_UNDEFINED_TABLE,
            format!(
                "{func}: the table of \"{}\" was dropped meanwhile",
                idx.name()
            ),
        )
        .hint(format!(
            "check the index still exists: SELECT \
             '{}'::pg_catalog.regclass",
            pgrx::spi::quote_qualified_identifier(
                idx.namespace(),
                idx.name()
            )
            .replace('\'', "''")
        ))
        .raise()
    };
    if !readable {
        errors::no_privilege(format!(
            "{func}: insufficient privilege — SELECT on \"{}\"'s \
             underlying table is required",
            idx.name()
        ))
        .hint("GRANT SELECT on the underlying table to this role")
        .raise();
    }
}

/// `(inserted, total, inserted / total)` with `total = total_vectors
/// + inserted`. Pure, for plain `#[test]`s.
fn drift_from_counts(
    total_vectors: u32,
    inserted_since_build: u32,
) -> (i64, i64, f64) {
    let inserted = inserted_since_build as i64;
    let total = total_vectors as i64 + inserted;
    let drift_fraction = if total == 0 {
        0.0
    } else {
        inserted as f64 / total as f64
    };
    (inserted, total, drift_fraction)
}

fn compute_drift(
    index: Index,
    meta: &metapage::MetaPage,
) -> (i64, i64, f64) {
    let inserted = metapage::read_inserted_count_fresh(index);
    drift_from_counts(meta.total_vectors, inserted)
}

/// Implements `cubelet.index_drift` (needs `SELECT`, see
/// [`require_readable`]).
pub(crate) fn index_drift(idx: PgRelation) -> (i64, i64, f64) {
    let (open, meta) =
        require_native_index(&idx, "cubelet.index_drift");
    require_readable(&idx, "cubelet.index_drift");
    compute_drift(open.index(), &meta)
}

/// Implements `cubelet.index_format`. Reads block 0 fresh without
/// refusing (`metapage::peek`), to diagnose an index every other call
/// rejects; `AccessShareLock` lets a running REINDEX finish first.
pub(crate) fn index_format(idx: PgRelation) -> (Option<i32>, bool) {
    let open = open_native(&idx, "cubelet.index_format");
    metapage::describe_format(metapage::peek(open.index()))
}

/// What `cubelet.reindex_native_indexes` did with one index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reindexed {
    /// Older than this build reads (a dry run reports only that).
    Stale,
    Rebuilt,
    /// Gone since the listing (dropped, renamed, or its schema
    /// dropped).
    Skipped,
}

impl Reindexed {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Stale => "stale",
            Self::Rebuilt => "rebuilt",
            Self::Skipped => "skipped",
        }
    }
}

/// Implements `cubelet.index_calibration` (needs `SELECT`, like
/// [`index_drift`]: the numbers describe the table's data).
#[allow(clippy::type_complexity)]
pub(crate) fn index_calibration(
    idx: PgRelation
) -> (
    Option<i32>,
    Option<i32>,
    Option<i32>,
    Option<i32>,
    Option<f32>,
    i32,
    Option<f32>,
    Option<bool>,
    Option<String>,
    i32,
) {
    let open = open_native(&idx, "cubelet.index_calibration");
    require_readable(&idx, "cubelet.index_calibration");
    let report = metapage::read(open.index()).calibration_report();
    (
        report.nprobe,
        report.pool,
        report.calib_nprobe,
        report.calib_pool,
        report.calib_recall,
        report.calib_samples,
        report.target_recall,
        report.calib_reached,
        report.queries_source.map(str::to_string),
        report.queries_count,
    )
}

/// Implements `cubelet.reindex_native_indexes`: `REINDEX INDEX` of
/// each index of an older format whose table the caller may REINDEX,
/// as the caller, so each is the statement the caller could type.
pub(crate) fn reindex_native_indexes(
    dry_run: bool
) -> Vec<(String, Reindexed)> {
    rebuild_native_indexes(stale_native_indexes(), dry_run)
}

/// The indexes [`reindex_native_indexes`] would rebuild, in name
/// order. Rebuilds follow by minutes, so one can be gone by then.
pub(crate) fn stale_native_indexes() -> Vec<String> {
    let candidates: Vec<(pg_sys::Oid, String)> =
        Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            c.oid,
                            pg_catalog.quote_ident(n.nspname) || '.'
                                || pg_catalog.quote_ident(c.relname)
                                AS name
                        FROM
                            pg_catalog.pg_class AS c
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = c.relnamespace
                        JOIN
                            pg_catalog.pg_am AS a
                            ON a.oid = c.relam
                        WHERE
                            a.amname = 'cubelet'
                            AND c.relkind = 'i'
                        ORDER BY n.nspname, c.relname
                    "#,
                    None,
                    &[],
                )
                .expect(
                    "pg_cubelet: reindex_native_indexes catalog \
                     query failed",
                )
                .map(|row| {
                    (
                        row.get_by_name::<pg_sys::Oid, _>("oid")
                            .expect(
                                "pg_cubelet: reindex_native_indexes \
                                 oid read failed",
                            )
                            .expect(
                                "pg_cubelet: pg_class.oid is never \
                                 NULL",
                            ),
                        row.get_by_name::<String, _>("name")
                            .expect(
                                "pg_cubelet: reindex_native_indexes \
                                 name read failed",
                            )
                            .expect(
                                "pg_cubelet: a quoted name is never \
                                 NULL",
                            ),
                    )
                })
                .collect()
        });

    let caller = pg::current_user();
    let mut listed = Vec::new();
    for (oid, name) in candidates {
        // Same bar as REINDEX itself: ownership of the table, not of
        // the index.
        if !pg::try_index_table(oid)
            .is_some_and(|table| pg::owns_relation(table, caller))
        {
            continue;
        }
        let stale =
            OpenIndex::open(oid, ACCESS_SHARE).is_some_and(|open| {
                metapage::stale_native_format(open.index()).is_some()
            });
        if stale {
            listed.push(name);
        }
    }
    listed
}

/// Rebuilds `names` in order, each in a subtransaction: an index that
/// is gone is `skipped` and costs only itself; any other error aborts
/// the call. Postgres keeps a committed subtransaction's locks to the
/// end of the statement's transaction, so every rebuilt index stays
/// locked until the call returns.
pub(crate) fn rebuild_native_indexes(
    names: Vec<String>,
    dry_run: bool,
) -> Vec<(String, Reindexed)> {
    let outcome = |name: &str| {
        if dry_run {
            return Reindexed::Stale;
        }
        let rebuilt = guard::isolated(AssertUnwindSafe(|| {
            Spi::run(&format!("REINDEX INDEX {name}"))
        }));
        match rebuilt {
            Ok(Ok(())) => Reindexed::Rebuilt,
            Ok(Err(e)) => {
                // internal
                error!(
                    "cubelet.reindex_native_indexes: REINDEX INDEX \
                     {name} failed: {e}"
                )
            }
            Err(gone) if gone.names_a_missing_relation() => {
                Reindexed::Skipped
            }
            Err(caught) => errors::error_with_code(
                caught.code,
                format!(
                    "cubelet.reindex_native_indexes: REINDEX INDEX \
                     {name} failed: {}",
                    caught.message
                ),
                None,
                None,
            ),
        }
    };
    names
        .into_iter()
        .map(|name| {
            let done = outcome(&name);
            (name, done)
        })
        .collect()
}

/// Implements `cubelet.schedule_maintenance`: upserts the schedule
/// and clears a park (the only way to retry one). Requires table
/// ownership (see [`require_table_owner`]); `scheduled_by` records
/// the caller.
pub(crate) fn schedule_maintenance(
    idx: PgRelation,
    drift_threshold: f64,
) {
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

/// `cubelet.auto_maintain`, off by default: without it scheduling
/// only reports drift and never REINDEXes unannounced.
fn auto_maintain_enabled() -> bool {
    crate::gucs::AUTO_MAINTAIN.get()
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

struct AttemptResult {
    reindexed: bool,
    drift_fraction: Option<f64>,
    gone: bool,
    error: Option<String>,
}

/// Whether the index is offline (an older format). A gone index is
/// not: the attempt reports it.
fn is_offline(index_relid: pg_sys::Oid) -> bool {
    OpenIndex::open(index_relid, ACCESS_SHARE).is_some_and(|open| {
        metapage::stale_native_format(open.index()).is_some()
    })
}

fn attempt(
    index_relid: pg_sys::Oid,
    drift_threshold: f64,
) -> AttemptResult {
    // Drift 1.0 reaches any threshold: a REINDEX is the only way back
    // online.
    let drift_threshold = if is_offline(index_relid) {
        0.0
    } else {
        drift_threshold
    };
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
        AttemptResult {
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
            drift_fraction: row
                .get_by_name::<f64, _>("drift_fraction")
                .expect(
                    "pg_cubelet: maintenance attempt drift_fraction \
                     query failed",
                ),
            gone: row
                .get_by_name::<bool, _>("gone")
                .expect(
                    "pg_cubelet: maintenance attempt gone query \
                     failed",
                )
                .expect(
                    "pg_cubelet: maintenance attempt gone \
                     unexpectedly NULL",
                ),
            error: row.get_by_name::<String, _>("error").expect(
                "pg_cubelet: maintenance attempt error query failed",
            ),
        }
    })
}

/// Deletes a schedule whose index no longer exists (dropped between
/// `schedule_maintenance` and this round).
fn purge_gone(index_relid: pg_sys::Oid) {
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
             {index_relid} purged — the index no longer exists"
        );
    }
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
    drift_fraction: f64,
) {
    let drift_fraction = if reindexed {
        0.0
    } else {
        drift_fraction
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
        &[
            index_relid.into(),
            drift_fraction.into(),
            reindexed.into(),
        ],
    )
    .expect("pg_cubelet: maintenance success record update failed");
}

/// One worker round; a no-op while `cubelet.auto_maintain` is off.
/// Returns how many indexes were REINDEXed.
pub(crate) fn run_round() -> u32 {
    if !auto_maintain_enabled() {
        return 0;
    }
    let mut reindexed = 0u32;
    for c in candidates() {
        let result = attempt(c.index_relid, c.drift_threshold);
        if result.gone {
            purge_gone(c.index_relid);
            continue;
        }
        if let Some(err) = result.error {
            record_failure(c.index_relid, &err);
            continue;
        }
        record_success(
            c.index_relid,
            result.reindexed,
            result.drift_fraction.unwrap_or(0.0),
        );
        if result.reindexed {
            reindexed += 1;
        }
    }
    reindexed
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
                inserted_since_build: drift.map(|d| d.0),
                total: drift.map(|d| d.1),
                drift_fraction: drift.map(|d| d.2),
                queue_parked: r.queue_parked,
                last_error: r.last_error,
                last_maintained_at: r.last_maintained_at,
            }
        })
        .collect()
}

/// `(index_name, drift)` for `index_relid` — `drift = None` (and a
/// `'<dropped:OID>'` name) if it no longer resolves.
fn live_drift(
    index_relid: pg_sys::Oid
) -> (String, Option<(i64, i64, f64)>) {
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
    let meta = metapage::read(index);
    warn_if_offline(index, &meta, "maintenance_status");
    (index.name(), Some(compute_drift(index, &meta)))
}

#[cfg(test)]
mod tests {
    use super::drift_from_counts;

    #[test]
    fn drift_from_counts_build_1000_insert_300() {
        let (inserted, total, drift_fraction) =
            drift_from_counts(1000, 300);
        assert_eq!(inserted, 300);
        assert_eq!(total, 1300);
        assert!(
            (drift_fraction - 300.0 / 1300.0).abs() < 1e-9,
            "drift_fraction = {drift_fraction}"
        );
        assert!((drift_fraction - 0.230769).abs() < 1e-5);
    }

    #[test]
    fn drift_from_counts_no_inserts_is_zero_drift() {
        assert_eq!(drift_from_counts(1000, 0), (0, 1000, 0.0));
    }

    #[test]
    fn drift_from_counts_empty_index_is_zero_drift_not_nan() {
        // An empty index must not divide by zero.
        assert_eq!(drift_from_counts(0, 0), (0, 0, 0.0));
    }

    #[test]
    fn drift_from_counts_all_inserted_is_full_drift() {
        // An index built empty and filled by inserts keeps
        // `total_vectors` 0: drift is 1.0.
        assert_eq!(drift_from_counts(0, 500), (500, 500, 1.0));
    }
}
