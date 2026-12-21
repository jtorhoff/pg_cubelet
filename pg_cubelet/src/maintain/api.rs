//! The schedule's SQL API: `cubelet.schedule_maintenance` and
//! `cubelet.maintenance_status`.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*, spi::Spi};

use super::{ACCESS_SHARE, Drift, compute_drift, require_native_index};
use crate::{
    engine::{buffer::OpenIndex, metapage},
    errors, pg,
    spi::format_sql,
};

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
/// the caller. A new threshold keeps the baseline: the build it was
/// read after is the same.
pub(crate) fn schedule_maintenance(
    idx: PgRelation,
    growth_threshold: f64,
    misfit_threshold: f64,
) {
    // 55000 for an index this build cannot read.
    let _ =
        require_native_index(&idx, "cubelet.schedule_maintenance");
    require_table_owner(&idx, "cubelet.schedule_maintenance");
    // What a HINT suggests: the defaults, the name quoted by
    // Postgres.
    let suggested = || {
        format_sql(
            "SELECT cubelet.schedule_maintenance(%L, 2.5, 0.03)",
            &[&format_sql("%I.%I", &[&idx.namespace(), &idx.name()])],
        )
    };
    // `infinity` passes: that trigger is off. NaN fails both.
    if growth_threshold.is_nan() || growth_threshold <= 1.0 {
        errors::invalid(format!(
            "cubelet.schedule_maintenance: growth_threshold must be \
             above 1, got {growth_threshold}"
        ))
        .hint(format!(
            "pass the records per built row to rebuild at, or \
             'infinity' for never: {}",
            suggested()
        ))
        .raise();
    }
    if misfit_threshold.is_nan() || misfit_threshold <= 0.0 {
        errors::invalid(format!(
            "cubelet.schedule_maintenance: misfit_threshold must be \
             above 0, got {misfit_threshold}"
        ))
        .hint(format!(
            "pass the rise of the mean residual to rebuild at, or \
             'infinity' for never: {}",
            suggested()
        ))
        .raise();
    }
    if growth_threshold.is_infinite()
        && misfit_threshold.is_infinite()
    {
        errors::Notice::new(
            "pg_cubelet: with both thresholds at 'infinity' the \
             worker never rebuilds the index, nor reads its lists",
        )
        .hint(suggested())
        .notice();
    }
    Spi::run_with_args(
        r#"
            INSERT INTO cubelet.index_maintenance (index_relid,
                growth_threshold, misfit_threshold, scheduled_by)
            VALUES
                ($1::OID::REGCLASS, $2, $3, CURRENT_USER::REGROLE)
            ON CONFLICT (index_relid) DO UPDATE SET growth_threshold
                = EXCLUDED.growth_threshold,
                misfit_threshold = EXCLUDED.misfit_threshold,
                scheduled_by = EXCLUDED.scheduled_by,
                queue_parked = FALSE, parked_reason = NULL,
                attempts = 0, last_error = NULL
        "#,
        &[
            idx.oid().into(),
            growth_threshold.into(),
            misfit_threshold.into(),
        ],
    )
    .expect("pg_cubelet: schedule_maintenance upsert failed");
}

/// One `cubelet.maintenance_status()` row.
pub(crate) struct MaintenanceStatusRow {
    pub(crate) index_name: String,
    pub(crate) growth_threshold: f64,
    pub(crate) misfit_threshold: f64,
    pub(crate) inserted_since_build: Option<i64>,
    pub(crate) total: Option<i64>,
    pub(crate) drift_fraction: Option<f64>,
    pub(crate) growth: Option<f64>,
    pub(crate) misfit: Option<f64>,
    pub(crate) queue_parked: bool,
    pub(crate) last_error: Option<String>,
    pub(crate) last_maintained_at: Option<TimestampWithTimeZone>,
}

struct ScheduleRow {
    index_relid: pg_sys::Oid,
    growth_threshold: f64,
    misfit_threshold: f64,
    growth: Option<f64>,
    misfit: Option<f64>,
    queue_parked: bool,
    last_error: Option<String>,
    last_maintained_at: Option<TimestampWithTimeZone>,
}

/// Implements `cubelet.maintenance_status`: one row per schedule with
/// a fresh drift read (the table holds a handful of rows) and the
/// growth and misfit the last round measured: a fresh one reads
/// every list page. A dropped index shows `'<dropped:OID>'` and
/// `NULL` drift, never an error.
pub(crate) fn maintenance_status() -> Vec<MaintenanceStatusRow> {
    let rows: Vec<ScheduleRow> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        index_relid::OID AS index_relid,
                        growth_threshold,
                        misfit_threshold,
                        last_growth,
                        last_misfit,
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
                index_relid: crate::spi::col(&row, "index_relid"),
                growth_threshold: crate::spi::col(
                    &row,
                    "growth_threshold",
                ),
                misfit_threshold: crate::spi::col(
                    &row,
                    "misfit_threshold",
                ),
                growth: crate::spi::opt(&row, "last_growth"),
                misfit: crate::spi::opt(&row, "last_misfit"),
                queue_parked: crate::spi::col(&row, "queue_parked"),
                last_error: crate::spi::opt(&row, "last_error"),
                last_maintained_at: crate::spi::opt(
                    &row,
                    "last_maintained_at",
                ),
            })
            .collect()
    });

    rows.into_iter()
        .map(|r| {
            let (index_name, drift) = live_drift(r.index_relid);
            MaintenanceStatusRow {
                index_name,
                growth_threshold: r.growth_threshold,
                misfit_threshold: r.misfit_threshold,
                inserted_since_build: drift.map(|d| d.inserted),
                total: drift.map(|d| d.total),
                drift_fraction: drift.map(|d| d.fraction),
                growth: r.growth,
                misfit: r.misfit,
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
    if !metapage::peek(index).1 {
        return (index.name(), None);
    }
    let meta = metapage::read(index);

    (index.name(), Some(compute_drift(index, &meta)))
}
