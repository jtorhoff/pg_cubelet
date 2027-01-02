//! `ambuild`'s body. The block layout is computed before any page is
//! written, so each page is written once, in increasing block order
//! (but the metapage, written again once calibrated):
//! - block 0: the metapage ([`metapage::write`]);
//! - block 1, filtered builds only: the filter-stats page
//!   ([`super::stats`]);
//! - the centroid directory: the center pages, then each group's
//!   ([`pages`]'s module docs);
//! - each list's page chain, lists in order, empty lists none (but
//!   a flat index's one list).
//!
//! A flat index (below `small_n_threshold` rows) is one list at a
//! zero centroid, with no k-means and no calibration. Its scans
//! rescore every record (`scan`'s module docs), so the codes go
//! unread, until VACUUM splits the list (`split`'s). Its chain has a
//! head page even when empty, so an insert always has one.
//!
//! `Index::extend_unshared` hands out sequential blocks to the new
//! relation, which no other backend writes yet, so the directory's
//! list heads are known arithmetically before any list page exists.
//!
//! Each row is encoded (`rabitq::encode_into`) against its centroid;
//! a cosine index encodes `x / |x|`. Codes depend only on `(seed,
//! row, centroid)`, so any `build_parallelism` writes the same bytes.
//! Each page is its own GenericXLog record.
//!
//! The build holds at most `cubelet.build_work_mem`
//! ([`Budget`]), unless k-means' least batch takes more
//! ([`kmeans::MIN_ROWS_PER_LIST`]; beside it the sample's draw
//! and sort, [`Budget::batch`]), and streams the rest through
//! external sorts: the k-means sample past its first batch
//! ([`SampleRows`]), then the records ([`Records`]). It runs in
//! phases, each shown in `pg_stat_progress_create_index` while it
//! runs and logged at `DEBUG1` with its wall time ([`Phases`]):
//! `count` (rows and live rows, from every block or random ones; a
//! table that fits half the memory is held here), `sample` (the
//! k-means and calibration rows, by place among the live rows),
//! `kmeans` (a batch of the sample at a time), `scan` (assign and
//! encode every row into the sort), `write` (the pages above, in
//! sort order) and `calibrate` (on the written lists; the metapage
//! is written again last). A flat build runs `count`, `scan` and
//! `write`.
//!
//! Each phase has its module: [`count`], [`train`] (`sample` and
//! `kmeans`), [`encode`] (`scan`), [`write`] and [`calibration`].
//! [`memory`] divides the setting, [`report`] holds what the build
//! tells the user, [`phases`] the phases' names, progress and log
//! and [`hooks`] the tests' levers.
//!
//! [`metapage::write`]: super::metapage::write
//! [`kmeans::MIN_ROWS_PER_LIST`]: super::kmeans::MIN_ROWS_PER_LIST
//! [`Budget`]: memory::Budget
//! [`Budget::batch`]: memory::Budget::batch
//! [`SampleRows`]: super::sorter::SampleRows

use std::sync::Arc;

use pgrx::prelude::*;

use super::{
    buffer::Index,
    calibrate,
    calibration_queries::Drawn,
    filter::FilterKind,
    groups::Grouping,
    heap::{IndexRow, ScanRange},
    kmeans::KMeans,
    metapage::{Fallback, MetaPage, QueriesSource},
    metric::Metric,
    options::Options,
    pages::{self, Packed},
    sorter::{Records, Values},
    source::{BatchRow, Count, runs},
};

use self::{
    calibration::{
        Calibration, calibrate_written, decide_calibration,
        plan_calibration,
    },
    count::count_rows,
    encode::encode,
    memory::Budget,
    phases::{Phases, report_blocks},
    report::report_no_rows,
    train::train,
    write::write_index,
};

mod calibration;
mod count;
mod encode;
mod hooks;
mod memory;
mod phases;
mod report;
mod train;
mod write;

pub(crate) use self::{phases::subphase_name, write::empty_index};
pub(super) use self::hooks::grouped_from;
#[cfg(feature = "pg_test")]
pub(crate) use self::hooks::{
    TEST_BATCH_ROWS, TEST_CANCEL_BATCHES, TEST_CANCEL_GROUPING,
    TEST_CANCEL_TRAINING, TEST_COUNT_BLOCKS, TEST_DIRECTORY_GROUPS,
    TEST_FIRST_DRAW, TEST_GROUPED_LISTS, TEST_HOLD_LIMIT,
    TEST_KEEP_ROWS, TEST_NEVER_HOLD, TEST_NO_HOLD_MEMORY,
    TEST_NO_KMEANS_MEMORY, TEST_NO_ROWS, TEST_NO_SAMPLE_MEMORY,
    TEST_OWN_SAMPLE, TEST_PAGE_ENTRIES, TEST_PROGRESS,
    TEST_SORT_MEMORY,
};
#[cfg(feature = "pg_test")]
pub(crate) use self::write::test_overwrite_directory_entry;
#[cfg(feature = "pg_test")]
pub(crate) use self::{memory::memory_hint, report::vacuum_hint};

/// The optional filter key column (`CREATE INDEX ... USING cubelet
/// (embedding <opclass>, tenant_id)`), validated before the build.
pub(crate) struct FilterSpec {
    /// The filter column's HEAP attribute number.
    pub(crate) heap_attnum: i16,
    /// Never [`FilterKind::None`].
    pub(crate) kind: FilterKind,
}

/// Raises for a vector with a NaN or infinite component, which the
/// native engine cannot encode: pgvector stores finite components
/// only. (A finite vector whose square overflows `f32`, 1e20 per
/// component, is stored: its code has an infinite `rnorm` and a zero
/// `dot`, its keys are NaN, and `nan_last` sorts them last, so it is
/// never a candidate and never an error.)
fn reject_non_finite(
    vector: &[f32],
    tid: pg_sys::ItemPointerData,
) {
    if let Some(at) = super::metric::first_non_finite(vector) {
        let (block, offset) =
            pgrx::itemptr::item_pointer_get_both(tid);
        crate::errors::bad_data(format!(
            "pg_cubelet: the vector at heap tuple \
             ({block},{offset}) has a non-finite value (NaN or \
             Infinity) in component {}: the native engine cannot \
             encode it",
            at + 1
        ))
        .hint(format!("fix or delete the row at ({block},{offset})"))
        .raise();
    }
}

/// A per-index seed for `seed = 0` (auto): the clock and the index
/// oid, so indexes built back to back do not share a rotation. Any
/// value gives the rotation's guarantees; it only has to vary.
fn derive_seed(index_relid: pg_sys::Oid) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    nanos
        ^ (index_relid.to_u32() as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
}

/// `row`'s entry, its vector checked finite; `None` for a NULL
/// vector.
fn read_row(
    row: &IndexRow<'_>,
    alive: bool,
    filter: Option<FilterKind>,
) -> Option<(BatchRow, Vec<f32>)> {
    let vector = row.vector()?;
    reject_non_finite(&vector, row.tid());
    let tid = pgrx::itemptr::item_pointer_get_both(row.tid());
    let (fval, fnull) = match row.filter_value() {
        Some(value) => (value, false),
        None => (0, filter.is_some()),
    };

    Some((
        BatchRow {
            tid,
            fval,
            fnull,
            alive,
        },
        vector,
    ))
}

/// What a number of rows says of the table's.
#[derive(Clone, Copy)]
enum RowCount {
    /// It has as many.
    Exact,
    /// Scaled up from some of its blocks.
    Estimate,
    /// Read so far.
    SoFar,
}

/// The error for `rows` more than a native index holds. An estimate
/// is over only well past the limit: the scan checks the rows it
/// reads.
fn over_row_limit(
    rows: u64,
    count: RowCount,
) -> Option<String> {
    let (least, about) = match count {
        RowCount::Exact => (rows, ""),
        RowCount::Estimate => (rows / 2, "about "),
        RowCount::SoFar => (rows, "at least "),
    };

    (least > u64::from(u32::MAX)).then(|| {
        format!(
            "pg_cubelet: a native index holds at most {} rows, the \
             table has {about}{rows}",
            u32::MAX
        )
    })
}

/// Raises for more rows than a native index holds.
fn check_rows(
    rows: u64,
    count: RowCount,
) {
    if let Some(message) = over_row_limit(rows, count) {
        crate::errors::limit(message)
            .hint("partition the table")
            .raise();
    }
}

/// What every build phase reads, resolved by [`build_index`], the
/// only place that builds one: the relations behind `heap`, `index`
/// and `index_info` stay open and locked for as long as it lives.
struct BuildCtx<'a> {
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    idx: Index<'a>,
    heap_id: pg_sys::Oid,
    owner: pg_sys::Oid,
    heap_attnum: i16,
    dim: u32,
    /// `dim`, as a length.
    dim_n: usize,
    /// The column is `halfvec`.
    half: bool,
    metric: Metric,
    opts: &'a Options,
    rebuild: bool,
    memory: Budget,
    seed: u64,
    /// Worker threads for k-means and the assign/encode pass
    /// (`options::build_parallelism`).
    parallelism: usize,
    batch_rows: usize,
    code_bytes: usize,
    /// The filter column's kind and heap attribute, if any.
    filter: Option<(FilterKind, i16)>,
}

impl BuildCtx<'_> {
    fn has_filter(&self) -> bool {
        self.filter.is_some()
    }

    /// The filter's kind for the heap scan. A NULL vector is
    /// skipped: nothing to score it against. A NULL filter value is
    /// indexed (unfiltered scans return the row) and never matches
    /// (`fnull`).
    fn scan_filter(&self) -> Option<FilterKind> {
        self.filter.map(|(kind, _)| kind)
    }

    /// The filter's kind and heap attribute, as the metapage
    /// stores them.
    fn meta_filter(&self) -> (FilterKind, i16) {
        self.filter.unwrap_or((FilterKind::None, 0))
    }

    /// Scans the heap; the live rows of `range`
    /// ([`build_scan`](super::heap::build_scan)).
    fn scan(
        &self,
        range: ScanRange,
        each: &mut dyn FnMut(IndexRow<'_>, bool),
    ) -> f64 {
        // SAFETY: the relations are open and locked (`BuildCtx`).
        unsafe {
            super::heap::build_scan(
                self.heap,
                self.index,
                self.index_info,
                self.scan_filter(),
                self.half,
                range,
                each,
            )
        }
    }

    fn read(
        &self,
        row: &IndexRow<'_>,
        alive: bool,
    ) -> Option<(BatchRow, Vec<f32>)> {
        read_row(row, alive, self.scan_filter())
    }

    /// Scans the heap's `chosen` blocks, run by run, reporting them
    /// as Postgres does a whole table's.
    fn scan_chosen(
        &self,
        chosen: &[u32],
        each: &mut dyn FnMut(IndexRow<'_>, bool),
    ) {
        let mut done = 0;
        report_blocks(done, chosen.len());
        for (i, (start, count)) in
            runs(chosen).into_iter().enumerate()
        {
            let first = i == 0;
            self.scan(
                ScanRange::Blocks {
                    start,
                    count,
                    first,
                },
                each,
            );
            done += count as usize;
            report_blocks(done, chosen.len());
            check_for_interrupts();
        }
    }
}

/// What the count phase found.
struct Counted {
    count: Count,
    /// The random blocks it read, or `None` for every block.
    chosen: Option<Vec<u32>>,
    /// The table's rows with a vector, and the live ones.
    rows: u64,
    live: u64,
    /// The median of live rows it kept at random: what the rows of
    /// a sample held as E3M4 are held less, where that is shorter.
    center: Arc<[f32]>,
}

/// Whether and how the build calibrates.
struct Plan {
    /// Flat by the counts; [`train`] can still find it flat, if the
    /// table lost its rows.
    planned_flat: bool,
    calibrating: bool,
    drawn: Option<Drawn>,
    queries_source: QueriesSource,
}

/// What [`train`] left for the later phases.
struct Trained {
    /// A flat index gets one zero centroid.
    km: KMeans,
    /// The groups its lists lie in.
    grouping: Grouping,
    /// `km`'s centroids and `grouping`'s centers as the pages hold
    /// them; those are what these read as.
    centroids: Vec<Packed>,
    centers: Vec<Packed>,
    /// The rows the sampler kept for calibration.
    found: Vec<(calibrate::Tid, Vec<f32>)>,
    /// Planned flat, or the counted rows were gone by the sample.
    is_flat: bool,
    /// What the metapage says it was built under: the reloption's,
    /// or more ([`train::fallen_flat`]).
    small_n_threshold: u32,
}

/// What the assign/encode pass left for the write.
struct Encoded {
    records: Records,
    values: Option<Values>,
    counts: Vec<u32>,
    nulls: u32,
    total: u64,
    /// The table's live rows, with a vector or not.
    heap_rows: f64,
}

/// What the write left: for calibration, and the row total for
/// `build_index`'s result.
struct Written {
    meta: MetaPage,
    heads: Vec<u32>,
    /// Each list's page count.
    pages: Vec<u32>,
    counts: Vec<u32>,
    total: u64,
}

/// The `ambuild` body (module docs). Returns `(heap_tuples,
/// index_tuples)` for `IndexBuildResult`: Postgres stores them as the
/// table's and the index's `reltuples`. `concurrent_copy` runs
/// where the build is a `REINDEX CONCURRENTLY`'s copy.
///
/// # Safety
/// `heap`, `index` and `index_info` are what `ambuild` was handed:
/// open and locked for the call.
// one arg per ambuild-resolved build input
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn build_index(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    heap_attnum: i16,
    dim: u32,
    half: bool,
    metric: Metric,
    opts: &Options,
    filter: Option<FilterSpec>,
    concurrent_copy: impl FnOnce(),
) -> (f64, f64) {
    // SAFETY: `ambuild` holds the new index open and locked.
    let idx = unsafe { Index::from_raw(index) };
    check_dimension(dim);
    super::shared::forget(idx);
    // SAFETY: what `ambuild` was handed.
    let rebuild =
        unsafe { is_rebuild(idx, index_info, concurrent_copy) };
    // SAFETY: `ambuild` holds the table open.
    let (heap_id, owner) =
        unsafe { ((*heap).rd_id, (*(*heap).rd_rel).relowner) };
    let dim_n = dim as usize;
    let memory = Budget::of_kb(crate::gucs::BUILD_WORK_MEM.get());
    let ctx = BuildCtx {
        heap,
        index,
        index_info,
        idx,
        heap_id,
        owner,
        heap_attnum,
        dim,
        dim_n,
        half,
        metric,
        opts,
        rebuild,
        memory,
        seed: if opts.seed == 0 {
            derive_seed(idx.oid())
        } else {
            opts.seed as u64
        },
        parallelism: crate::engine::options::build_parallelism(),
        batch_rows: memory.batch_rows(dim_n),
        code_bytes: pages::code_bytes(dim_n),
        filter: filter.as_ref().map(|f| (f.kind, f.heap_attnum)),
    };
    let mut phases = Phases::start();

    let (counted, held) = count_rows(&ctx, &mut phases);
    let plan = plan_calibration(&ctx, &counted);
    let trained = train(
        &ctx,
        &counted,
        &plan,
        held.as_ref().map(|(rows, _)| rows),
        &mut phases,
    );
    let calibration =
        decide_calibration(&ctx, &counted, &plan, &trained);
    let (mut encoded, pass) = encode(
        &ctx,
        counted.rows,
        &trained,
        held,
        &calibration,
        &mut phases,
    );
    let heap_rows = encoded.heap_rows;
    if encoded.total == 0 && !trained.is_flat {
        // A concurrent build's table lost every row since the
        // sample. Lists without a row have no page, so an insert
        // would find none to go to: written flat, as a build on an
        // empty table is.
        report_no_rows(&ctx, &plan, counted.live, "read");
        encoded.counts = vec![0];
        write_index(
            &ctx,
            encoded,
            &train::fallen_flat(&ctx, &counted),
            Fallback::None,
            &mut phases,
        );
        phases.report();

        return (heap_rows, 0.0);
    }
    let written = write_index(
        &ctx,
        encoded,
        &trained,
        calibration.fallback(),
        &mut phases,
    );
    let total = written.total;
    if let Calibration::Run(queries) = &calibration {
        calibrate_written(
            &ctx,
            written,
            pass,
            &trained,
            queries,
            &plan,
            &mut phases,
        );
    }
    phases.report();

    (heap_rows, total as f64)
}

/// Raises for more dimensions than a list page holds. Checked
/// whatever the table's size, and before the heap scan: a table
/// that builds flat today becomes clustered at a later REINDEX,
/// which would fail then instead of now
/// (`pages::max_dimension`).
fn check_dimension(dim: u32) {
    if dim as usize > pages::max_dimension() {
        crate::errors::limit(format!(
            "pg_cubelet: an index supports at most {} dimensions (a \
             block of codes must fit one {}-byte page); column has \
             {dim}",
            pages::max_dimension(),
            pg_sys::BLCKSZ,
        ))
        .hint("reduce the dimension")
        .raise();
    }
}

/// Whether this build is a rebuild. A concurrent one also runs
/// `concurrent_copy`.
///
/// REINDEX, VACUUM FULL, CLUSTER and TRUNCATE rebuild through
/// `reindex_index`, which marks the index; CREATE INDEX does not
/// (nor ALTER TABLE .. TYPE, nor TRUNCATE of a table created in
/// the same transaction). REPACK (CONCURRENTLY) builds a copy on a
/// table of its own. REINDEX CONCURRENTLY builds an
/// unmarked copy, so a concurrent build that does not report
/// itself as CREATE INDEX CONCURRENTLY is a rebuild. With
/// `track_activities` off nothing is reported: the safe side,
/// as a rebuild's WARNING redacts what a non-owner sees.
///
/// # Safety
/// `index_info` is what `ambuild` was handed, for the call.
unsafe fn is_rebuild(
    idx: Index,
    index_info: *mut pg_sys::IndexInfo,
    concurrent_copy: impl FnOnce(),
) -> bool {
    // SAFETY: the caller's.
    let concurrent = unsafe { (*index_info).ii_Concurrent };
    let rebuild = crate::pg::reindex_is_processing(idx.oid())
        || idx.is_repack_copy()
        || (concurrent
            && !crate::pg::reports_create_index_concurrently());
    if rebuild && concurrent {
        concurrent_copy();
    }

    rebuild
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exact count is refused past `u32::MAX` rows, a scaled-up
    /// one past twice that; the error says which count it was.
    #[test]
    fn an_estimate_is_refused_only_well_past_the_row_limit() {
        let max = u64::from(u32::MAX);

        for (last, count, has) in [
            (max, RowCount::Exact, "has 4294967296"),
            (max, RowCount::SoFar, "has at least 4294967296"),
            (2 * max + 1, RowCount::Estimate, "has about 8589934592"),
        ] {
            assert_eq!(over_row_limit(last, count), None);
            let error = over_row_limit(last + 1, count)
                .expect("over the limit");
            assert!(error.ends_with(has), "{error}");
        }
    }
}
