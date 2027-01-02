//! Reading an index's state: drift, overread, on-disk format and
//! calibration.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*};

use super::{
    api::require_table_owner, compute_drift, debt, open_native,
    require_native_index,
};
use crate::{
    engine::{
        calibration_queries::Purpose, heap::OpenTable, metapage,
    },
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
                "{func}: the table of {} was dropped meanwhile",
                format_sql("%I.%I", &[&idx.namespace(), &idx.name()])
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
        let role = pg::role_name(pg::current_user());
        errors::no_privilege(format!(
            "{func}: insufficient privilege: SELECT on the table of \
             {} is required",
            format_sql("%I.%I", &[&idx.namespace(), &idx.name()])
        ))
        .hint(format_sql(
            "as the table's owner: GRANT SELECT ON %s TO %I",
            &[
                &crate::catalog::display_name_of(table_relid),
                &role.unwrap_or_default(),
            ],
        ))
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

/// The table of `idx`, or 55P03 for `func` while another's lock on it
/// is in the way, with `hint`, a template that takes the index's
/// name. DDL locks the table before the index, whose lock the
/// argument holds: waiting here could deadlock with it. The index is
/// there, so its table is.
pub(super) fn table_if_free(
    idx: &PgRelation,
    func: &str,
    hint: &'static str,
) -> OpenTable {
    let Some(table) = OpenTable::of_index_if_free(idx.oid()) else {
        let name =
            format_sql("%I.%I", &[&idx.namespace(), &idx.name()]);
        errors::SqlError::new(
            PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE,
            format!("{func}: the table of {name} is locked"),
        )
        .hint(format_sql(hint, &[&name]))
        .raise()
    };

    table
}

/// Implements `cubelet.index_overread`: `(records, queries,
/// queries_source, codes, shadow_codes, overread)` of a shadow test
/// (`engine::shadow`), `NULL`s and a NOTICE where it cannot tell.
/// 55P03 while another's lock on the table is in the way. For its
/// owner, as whom it reads the rows and `calibration_queries`.
#[allow(clippy::type_complexity)]
pub(crate) fn index_overread(
    idx: PgRelation
) -> (
    Option<i64>,
    Option<i32>,
    Option<String>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
) {
    const FUNC: &str = "cubelet.index_overread";
    let (open, meta) = require_native_index(&idx, FUNC);
    require_table_owner(&idx, FUNC);
    let name = format_sql("%I.%I", &[&idx.namespace(), &idx.name()]);
    let table = table_if_free(
        &idx,
        FUNC,
        "try again once that transaction has ended: SELECT * FROM \
         cubelet.index_overread(%L)",
    );
    let (queries, source) = debt::draw_queries(
        &table,
        open.index(),
        &meta,
        Purpose::Test(idx.oid()),
    );
    let reading =
        match debt::measure(&table, open.index(), &meta, queries) {
            Ok(reading) => reading,
            Err(why) => {
                let notice = errors::Notice::new(format!(
                    "{FUNC}: {name} cannot be tested: {why}"
                ));
                match why.remedy(&name) {
                    Some(remedy) => notice.hint(remedy),
                    None => notice,
                }
                .notice();

                return (None, None, None, None, None, None);
            }
        };

    (
        Some(reading.records as i64),
        Some(reading.queries as i32),
        Some(source.as_str().to_string()),
        Some(reading.codes),
        Some(reading.shadow_codes),
        Some(reading.overread),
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
