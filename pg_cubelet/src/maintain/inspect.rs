//! Reading an index's state: drift, on-disk format and calibration.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*};

use super::{
    compute_drift, open_native, require_native_index, warn_if_offline,
};
use crate::{engine::metapage, errors, pg};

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
            spi::quote_qualified_identifier(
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

/// Implements `cubelet.index_drift` (needs `SELECT`, see
/// [`require_readable`]): NULL counts and drift 1.0 for an older
/// layout tag ([`super::Drift::OlderTag`]).
pub(crate) fn index_drift(
    idx: PgRelation
) -> (Option<i64>, Option<i64>, Option<f64>) {
    let (open, meta) =
        require_native_index(&idx, "cubelet.index_drift");
    require_readable(&idx, "cubelet.index_drift");
    let (inserted, total, drift) =
        compute_drift(open.index(), &meta).columns();
    (inserted, total, Some(drift))
}

/// Implements `cubelet.index_format`. Reads block 0 fresh without
/// refusing (`metapage::peek`), to diagnose an index every other call
/// rejects; `AccessShareLock` lets a running REINDEX finish first.
pub(crate) fn index_format(idx: PgRelation) -> (Option<i32>, bool) {
    let open = open_native(&idx, "cubelet.index_format");
    metapage::describe_format(metapage::peek(open.index()))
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
    Option<String>,
) {
    let open = open_native(&idx, "cubelet.index_calibration");
    require_readable(&idx, "cubelet.index_calibration");
    let meta = metapage::read_or_older_tag(open.index());
    warn_if_offline(open.index(), &meta, "cubelet.index_calibration");
    let report = meta
        .map_or(metapage::CalibrationReport::NONE, |meta| {
            meta.calibration_report()
        });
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
        report.precision.map(str::to_string),
        report.fallback.map(str::to_string),
    )
}
