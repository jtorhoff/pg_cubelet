//! The schedule's SQL API: `cubelet.schedule_maintenance` and
//! `cubelet.maintenance_status`.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{PgRelation, prelude::*, spi::Spi};

use super::{ACCESS_SHARE, Drift, compute_drift, open_native};
use crate::{
    catalog,
    engine::{buffer::OpenIndex, metapage},
    errors, guard, pg,
    spi::{format_sql, read_one},
};

/// Requires the caller to own `idx`'s table (or be a member of the
/// owner, or superuser): what `REINDEX` itself checks. Otherwise any
/// caller with `EXECUTE` (PUBLIC) could schedule someone else's index
/// for a worker REINDEX. `_maintenance_attempt`'s `SET ROLE` keeps
/// the REINDEX itself from running with the worker's privilege.
pub(super) fn require_table_owner(
    idx: &PgRelation,
    func: &str,
) {
    let table_relid = pg::index_table(idx.oid());

    if !pg::owns_relation(table_relid, pg::current_user()) {
        let error = errors::no_privilege(format!(
            "{func}: must own the table of {} (or be superuser)",
            format_sql("%I.%I", &[&idx.namespace(), &idx.name()])
        ));
        // Not by SPI: some callers' `search_path` is not pinned.
        let owner =
            pg::relation_owner(table_relid).and_then(pg::role_name);
        match owner {
            Some(owner) => error.hint(format_sql(
                "run it as the table's owner or a superuser: SET \
                 ROLE %I",
                &[&owner],
            )),
            None => error,
        }
        .raise();
    }
}

/// Implements `cubelet.schedule_maintenance`: upserts the schedule
/// and clears a park (the only way to retry one) and the pause after
/// rebuilds that failed. Requires table
/// ownership (see [`require_table_owner`]); `scheduled_by` records
/// the caller. A new threshold keeps the debt run up so far.
pub(crate) fn schedule_maintenance(
    idx: PgRelation,
    debt_threshold: f64,
) {
    pg::with_safe_search_path(|| schedule(idx, debt_threshold));
}

fn schedule(
    idx: PgRelation,
    debt_threshold: f64,
) {
    let open = open_native(&idx, "cubelet.schedule_maintenance");
    let index = open.index();
    if index.is_temporary() {
        errors::unsupported(format!(
            "cubelet.schedule_maintenance: index {} is on a \
             temporary table, which the maintenance worker cannot \
             read",
            index.qualified_name()
        ))
        .hint(format!(
            "rebuild it in the session that made it: {}",
            index.reindex_hint()
        ))
        .raise();
    }
    // 55000 for an index this build cannot read.
    metapage::read(index);
    require_table_owner(&idx, "cubelet.schedule_maintenance");
    // `infinity` passes: never. NaN does not.
    if debt_threshold.is_nan() || debt_threshold <= 0.0 {
        errors::invalid(format!(
            "cubelet.schedule_maintenance: debt_threshold must be \
             above 0, got {debt_threshold}"
        ))
        .hint(format_sql(
            "pass the search debt to warn at, in rebuilds, or \
             'infinity' to leave the index alone: SELECT \
             cubelet.schedule_maintenance(%L, 1)",
            &[&format_sql("%I.%I", &[&idx.namespace(), &idx.name()])],
        ))
        .raise();
    }
    Spi::run_with_args(
        r#"
            INSERT INTO cubelet.index_maintenance (index_relid,
                debt_threshold, scheduled_by)
            VALUES
                ($1::OID::REGCLASS, $2, $3::OID::REGROLE)
            ON CONFLICT (index_relid) DO UPDATE SET debt_threshold
                = EXCLUDED.debt_threshold,
                warned_file = NULL,
                scheduled_by = EXCLUDED.scheduled_by,
                queue_parked = FALSE, parked_reason = NULL,
                attempts = 0, last_error = NULL,
                retry_after = NULL
        "#,
        // By oid: cast to REGROLE, a name is read as SQL reads
        // one.
        &[
            idx.oid().into(),
            debt_threshold.into(),
            pg::current_user().into(),
        ],
    )
    .expect("pg_cubelet: schedule_maintenance upsert failed");
}

/// One `cubelet.maintenance_status()` row.
pub(crate) struct MaintenanceStatusRow {
    pub(crate) index_name: String,
    pub(crate) debt_threshold: f64,
    pub(crate) inserted_since_build: Option<i64>,
    pub(crate) total: Option<i64>,
    pub(crate) drift_fraction: Option<f64>,
    /// In rebuilds.
    pub(crate) debt: Option<f64>,
    pub(crate) overread: Option<f64>,
    pub(crate) queue_parked: bool,
    pub(crate) last_error: Option<String>,
    pub(crate) last_maintained_at: Option<TimestampWithTimeZone>,
    /// While it lies ahead.
    pub(crate) retry_after: Option<TimestampWithTimeZone>,
}

struct ScheduleRow {
    index_relid: pg_sys::Oid,
    debt_threshold: f64,
    debt: Option<f64>,
    overread: Option<f64>,
    queue_parked: bool,
    last_error: Option<String>,
    last_maintained_at: Option<TimestampWithTimeZone>,
    retry_after: Option<TimestampWithTimeZone>,
}

/// Implements `cubelet.maintenance_status`: one row per schedule with
/// a fresh drift read (the table holds a handful of rows) and the
/// debt and excess of the last round's ledger, `NULL` once the index
/// has another file, which no round has seen yet. A dropped index
/// shows `'<dropped:OID>'` and `NULL` drift, never an error.
pub(crate) fn maintenance_status() -> Vec<MaintenanceStatusRow> {
    pg::with_safe_search_path(status_rows)
}

fn status_rows() -> Vec<MaintenanceStatusRow> {
    let rows: Vec<ScheduleRow> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        index_relid::OID AS index_relid,
                        debt_threshold,
                        CASE
                            WHEN ledger_file
                                = pg_catalog.pg_relation_filenode(
                                    index_relid
                                ) THEN debt
                        END AS debt,
                        CASE
                            WHEN zero_reading IS NOT NULL
                                AND ledger_file
                                = pg_catalog.pg_relation_filenode(
                                    index_relid
                                ) THEN overread
                        END AS overread,
                        queue_parked,
                        last_error,
                        last_maintained_at,
                        CASE
                            WHEN retry_after > NOW() THEN retry_after
                        END AS retry_after
                    FROM cubelet.index_maintenance
                    ORDER BY index_relid::OID
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: maintenance_status scan failed")
            .map(|row| ScheduleRow {
                index_relid: crate::spi::col(&row, "index_relid"),
                debt_threshold: crate::spi::col(
                    &row,
                    "debt_threshold",
                ),
                debt: crate::spi::opt(&row, "debt"),
                overread: crate::spi::opt(&row, "overread"),
                queue_parked: crate::spi::col(&row, "queue_parked"),
                last_error: crate::spi::opt(&row, "last_error"),
                last_maintained_at: crate::spi::opt(
                    &row,
                    "last_maintained_at",
                ),
                retry_after: crate::spi::opt(&row, "retry_after"),
            })
            .collect()
    });

    rows.into_iter()
        .map(|r| {
            let (index_name, drift) = live_drift(r.index_relid);
            MaintenanceStatusRow {
                index_name,
                debt_threshold: r.debt_threshold,
                inserted_since_build: drift.map(|d| d.inserted),
                total: drift.map(|d| d.total),
                drift_fraction: drift.map(|d| d.fraction),
                debt: r.debt,
                overread: r.overread,
                queue_parked: r.queue_parked,
                last_error: r.last_error,
                last_maintained_at: r.last_maintained_at,
                retry_after: r.retry_after,
            }
        })
        .collect()
}

/// `(index_name, drift)` for `index_relid` — `drift = None` (and a
/// `'<dropped:OID>'` name) if it no longer resolves, and `None` for
/// an index this build cannot read, a temporary one, which only its
/// session can, or one whose table the caller may not `SELECT` from
/// (`index_drift` refuses those). A read that raises is a WARNING, so
/// one such index leaves the other rows and its own `last_error`
/// readable.
fn live_drift(index_relid: pg_sys::Oid) -> (String, Option<Drift>) {
    let exists = read_one::<bool>(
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
        // Another kind of relation: the index was dropped, and its
        // OID reused.
        let name = pg::relation_name(index_relid).map_or_else(
            || format!("<dropped:{index_relid}>"),
            |(_, name)| name,
        );

        return (name, None);
    };
    let index = open.index();
    let may_read = catalog::has_select_privilege(index.table_oid())
        == Some(true);
    if !may_read || index.is_temporary() {
        return (index.name(), None);
    }
    // A block 0 that cannot be read (a checksum, the disk) raises.
    let drift = guard::rolled_back_caught_unless(
        AssertUnwindSafe(|| {
            metapage::peek(index)
                .1
                .then(|| compute_drift(index, &metapage::read(index)))
        }),
        guard::Caught::ends_the_call,
    )
    .unwrap_or_else(|caught| {
        errors::Notice::new(format!(
            "pg_cubelet: reading index {} failed: {} (SQLSTATE {})",
            index.qualified_name(),
            caught.message,
            guard::sqlstate(caught.code)
        ))
        .hint(format!("if the error stays: {}", index.reindex_hint()))
        .warning();

        None
    });

    (index.name(), drift)
}
