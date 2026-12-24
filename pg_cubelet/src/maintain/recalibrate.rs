//! `cubelet.recalibrate` and the worker's own (`super::debt`): a new
//! probe count for an index as it is, without a REINDEX.

#![forbid(unsafe_code)]

use pgrx::PgRelation;

use super::{
    api::require_table_owner, debt, inspect::table_if_free,
    require_native_index,
};
use crate::{
    engine::{
        buffer::Index,
        calibrate::Outcome,
        calibration_queries::Purpose,
        heap::OpenTable,
        metapage::{self, MetaPage, QueriesSource},
        options, recalibrate,
        shadow::Untestable,
    },
    errors, pg,
    spi::format_sql,
};

/// The default probe count before and now, and what was measured.
pub(super) struct Recalibrated {
    pub(super) old: u32,
    pub(super) nprobe: u32,
    pub(super) found: Outcome,
}

/// Measures the probe count of `index` on `queries`, drawn from
/// `source`, or on rows of `table`, and stores it.
pub(super) fn measure_anew(
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
    queries: Option<Vec<Vec<f32>>>,
    source: QueriesSource,
) -> Result<Recalibrated, Untestable> {
    let target = options::effective(index).target_recall;
    let found = recalibrate::measure(
        index,
        table.heap(),
        meta,
        target,
        queries,
    )?;
    metapage::set_calibration(
        index,
        meta.n_lists,
        &found,
        target,
        source,
    );

    Ok(Recalibrated {
        old: meta.default_nprobe(),
        nprobe: metapage::read(index).default_nprobe(),
        found,
    })
}

/// Implements `cubelet.recalibrate`: `(old_nprobe, nprobe, recall,
/// reached)`. An index it cannot measure keeps its count, with a
/// NOTICE saying why and `NULL`s for what was not measured.
pub(crate) fn recalibrate(
    idx: PgRelation
) -> (Option<i32>, Option<i32>, Option<f32>, Option<bool>) {
    const FUNC: &str = "cubelet.recalibrate";
    pg::refuse_read_only(c"cubelet.recalibrate()");
    let (open, meta) = require_native_index(&idx, FUNC);
    require_table_owner(&idx, FUNC);
    let name = format_sql("%I.%I", &[&idx.namespace(), &idx.name()]);
    let table = table_if_free(
        &idx,
        FUNC,
        "try again once that transaction has ended: SELECT * FROM \
         cubelet.recalibrate(%L)",
    );
    let (queries, source) = debt::draw_queries(
        &table,
        open.index(),
        &meta,
        Purpose::Recalibrate(idx.oid()),
    );

    match measure_anew(&table, open.index(), &meta, queries, source) {
        Ok(new) => (
            Some(new.old as i32),
            Some(new.nprobe as i32),
            Some(new.found.recall as f32),
            Some(new.found.reached),
        ),
        Err(why) => {
            errors::Notice::new(format!(
                "{FUNC}: {name} keeps its probe count: {why}"
            ))
            .notice();
            let kept = (!meta.is_flat())
                .then(|| meta.default_nprobe() as i32);

            (kept, kept, None, None)
        }
    }
}
