//! Reading an index's state: drift, fit, on-disk format and
//! calibration.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*};

use super::{compute_drift, open_native, require_native_index};
use crate::{
    engine::{fit, metapage},
    errors, pg,
    spi::format_sql,
};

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
        .hint(format_sql(
            "check the index still exists: SELECT \
             %L::pg_catalog.regclass",
            &[&format_sql("%I.%I", &[&idx.namespace(), &idx.name()])],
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

/// Implements `cubelet.index_drift` (needs `SELECT`, see
/// [`require_readable`]).
pub(crate) fn index_drift(
    idx: PgRelation
) -> (Option<i64>, Option<i64>, Option<f64>) {
    let (open, meta) =
        require_native_index(&idx, "cubelet.index_drift");
    require_readable(&idx, "cubelet.index_drift");
    let drift = compute_drift(open.index(), &meta);

    (
        Some(drift.inserted),
        Some(drift.total),
        Some(drift.fraction),
    )
}

/// Implements `cubelet.index_fit` (needs `SELECT`, see
/// [`require_readable`]): `(records, built_records, growth,
/// mean_residual, overflowed)` from every list page
/// (`engine::fit`), all `NULL` for a flat index.
#[allow(clippy::type_complexity)]
pub(crate) fn index_fit(
    idx: PgRelation
) -> (
    Option<i64>,
    Option<i64>,
    Option<f64>,
    Option<f64>,
    Option<i64>,
) {
    let (open, meta) =
        require_native_index(&idx, "cubelet.index_fit");
    require_readable(&idx, "cubelet.index_fit");
    let Some(fit) = fit::measure(open.index(), &meta) else {
        return (None, None, None, None, None);
    };

    (
        Some(fit.records as i64),
        Some(i64::from(meta.total_vectors)),
        fit.growth(meta.total_vectors),
        Some(fit.mean_residual),
        Some(fit.overflowed as i64),
    )
}

/// Implements `cubelet.index_format`. Reads block 0 fresh without
/// refusing (`metapage::peek`), to diagnose an index every other call
/// rejects; `AccessShareLock` lets a running REINDEX finish first.
pub(crate) fn index_format(idx: PgRelation) -> (Option<i32>, bool) {
    let open = open_native(&idx, "cubelet.index_format");

    metapage::peek(open.index())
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
    Option<String>,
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
        report.fallback.map(str::to_string),
    )
}
