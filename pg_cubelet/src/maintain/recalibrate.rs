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
        calibration_queries::Purpose,
        heap::OpenTable,
        metapage::{self, MetaPage, QueriesSource},
        options,
        recalibrate::{self, Measured, Unmeasurable},
    },
    errors, pg,
    spi::format_sql,
};

/// The default probe count before and now, and what was measured.
pub(super) struct Recalibrated {
    pub(super) old: u32,
    pub(super) nprobe: u32,
    pub(super) target: f64,
    pub(super) measured: Measured,
}

/// Measures the probe count of `index` on `queries`, drawn from
/// `source`, or on rows of `table`, and stores it.
pub(super) fn measure_anew(
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
    queries: Option<Vec<Vec<f32>>>,
    source: QueriesSource,
) -> Result<Recalibrated, Unmeasurable> {
    let target = options::effective(index).target_recall;
    let measured = recalibrate::measure(
        index,
        table.heap(),
        meta,
        target,
        queries,
    )?;
    metapage::set_calibration(
        index,
        measured.lists,
        &measured.found,
        target,
        source,
    );

    Ok(Recalibrated {
        old: meta.default_nprobe(),
        nprobe: metapage::read(index).default_nprobe(),
        target,
        measured,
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
    let index = open.index();
    let done = match recalibrate::refused(index, &meta, None) {
        Some(why) => Err(why),
        None => {
            let (queries, source) = debt::draw_queries(
                &table,
                index,
                &meta,
                Purpose::Recalibrate(idx.oid()),
            );

            measure_anew(&table, index, &meta, queries, source)
        }
    };

    match done {
        Ok(new) => (
            Some(new.old as i32),
            Some(new.nprobe as i32),
            Some(new.measured.found.recall as f32),
            Some(new.measured.found.reached),
        ),
        Err(why) => {
            let notice = errors::Notice::new(format!(
                "{FUNC}: {name} keeps its probe count: {why}"
            ));
            match why {
                Unmeasurable::BuiltFlat => notice.hint(format_sql(
                    "REINDEX INDEX CONCURRENTLY %s;",
                    &[&name],
                )),
                _ => notice,
            }
            .notice();
            let kept = (!meta.is_flat())
                .then(|| meta.default_nprobe() as i32);

            (kept, kept, None, None)
        }
    }
}
