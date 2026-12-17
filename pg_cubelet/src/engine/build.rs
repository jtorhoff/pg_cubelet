//! `ambuild`'s body. The block layout is computed before any page is
//! written, so each page is written once, in increasing block order
//! (but the metapage, written again once calibrated):
//! - block 0: the metapage ([`metapage::write`]);
//! - block 1, filtered builds only: the filter-stats page
//!   ([`super::stats`]);
//! - the centroid directory ([`pages::dir_page_count`]);
//! - each list's page chain, lists in order, empty lists none (but
//!   a flat index's one list).
//!
//! A flat index (below `small_n_threshold` rows) is one list at a
//! zero centroid, with no k-means and no calibration. Its scan reads
//! the heap, so the codes go unread. The list holds every row's TID
//! for VACUUM and for `CREATE INDEX CONCURRENTLY`'s `validate_index`,
//! which re-inserts the heap rows the index does not list. Its chain
//! has a head page even when empty, so an insert always has one.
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
//! The build holds at most `maintenance_work_mem`, capped at 4 GB
//! ([`build_memory`]), unless k-means' least sample takes more
//! ([`kmeans::MIN_ROWS_PER_LIST`]), and streams the rest through an
//! external sort ([`Records`]). It runs in phases, each logged at
//! `DEBUG1` with its wall time ([`Phases`]): `count` (rows and live
//! rows, from every block or random ones; a table that fits half the
//! memory is held here), `sample` (the k-means and calibration rows,
//! by place among the live rows), `kmeans`, `scan` (assign and encode
//! every row into the sort), `write` (the pages above, in sort order)
//! and `calibrate` (on the written lists; the metapage is written
//! again last). A flat build runs `count`, `scan` and `write`.

use std::borrow::Cow;
use std::cell::Cell;
use std::thread;

use pgrx::prelude::*;

use super::{
    calibrate,
    kmeans::{self, KMeans, MAX_SAMPLE_SIZE},
    filter::FilterKind,
    heap::{IndexRow, ScanRange},
    metapage::{
        self, Fallback, INVALID_BLOCK, MetaPage, QueriesSource,
    },
    buffer::{self, Image, Index},
    metric::{Metric, normalise_into},
    options::{CheckedRow, Options},
    pages::{self, ListBody, ListRecord},
    rabitq::{self, Code, EncodeScratch},
    rebuild::Rebuild,
    rotation::Rotation,
    scan::ASSUMED_TOP_K,
    sorter::{Records, Values},
    source::{
        Batch, BatchRow, COUNT_BLOCKS, Count, HeldRows, Sampler,
        draw_blocks, runs,
    },
    stats::FilterStats,
};
use crate::calibration_queries::{self, Drawn};

/// Rows per assign-and-encode batch.
const ASSIGN_BATCH_ROWS: usize = 65_536;

/// Wall time and `RssAnon` per build phase, logged at `DEBUG1` once
/// the build is done: at the phase's end and its peak, from samples
/// the phase takes as it goes ([`Phases::sample`]). `sample` includes
/// drawing the `calibration_queries` sample.
struct Phases {
    last: std::time::Instant,
    peak: Cell<Option<u64>>,
    done: Vec<PhaseTime>,
}

/// One finished phase; `rss` is `RssAnon` at its end and its peak.
struct PhaseTime {
    name: &'static str,
    seconds: f64,
    rss: Option<(u64, u64)>,
}

/// Rows between two [`Phases::sample`]s in the heap scan.
const SCAN_SAMPLE_ROWS: usize = 4096;

impl Phases {
    fn start() -> Self {
        Self {
            last: std::time::Instant::now(),
            peak: Cell::new(None),
            done: Vec::new(),
        }
    }

    /// Folds the current `RssAnon` into this phase's peak.
    fn sample(&self) {
        if let Some(bytes) = rss_anon_bytes() {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            self.peak.set(Some(peak));
        }
    }

    fn end(
        &mut self,
        name: &'static str,
    ) {
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        let rss = rss_anon_bytes().map(|bytes| {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            (bytes, peak)
        });
        self.done.push(PhaseTime { name, seconds, rss });
        self.peak.set(None);
        self.last = now;
    }

    fn report(&self) {
        debug1!("pg_cubelet: build phases: {}", self.line());
    }

    /// `<name> <seconds> s` per phase, `RssAnon` in parentheses,
    /// phases separated by `", "`.
    fn line(&self) -> String {
        let mut line = String::new();
        for (i, phase) in self.done.iter().enumerate() {
            if i > 0 {
                line.push_str(", ");
            }
            let PhaseTime { name, seconds, rss } = phase;
            line.push_str(&format!("{name} {seconds:.2} s"));
            if let Some((bytes, peak)) = rss {
                let label = if i == 0 {
                    "RssAnon "
                } else {
                    ""
                };
                line.push_str(&format!(
                    // No ", " inside: it separates phases.
                    " ({label}{:.2} GB; peak {:.2} GB)",
                    *bytes as f64 / 1e9,
                    *peak as f64 / 1e9
                ));
            }
        }
        line
    }
}

/// The backend's private resident memory, which, unlike `ps` RSS,
/// leaves out `shared_buffers`.
#[cfg(target_os = "linux")]
fn rss_anon_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status_kb(&status, "RssAnon:")
}

#[cfg(not(target_os = "linux"))]
fn rss_anon_bytes() -> Option<u64> {
    None
}

/// The `<field> <n> kB` line of a `/proc` status file, in bytes.
#[cfg(any(target_os = "linux", test))]
fn status_kb(
    text: &str,
    field: &str,
) -> Option<u64> {
    let kb = text
        .lines()
        .find_map(|l| l.strip_prefix(field))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kb * 1024)
}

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

/// Says that a build fell back: a NOTICE to a
/// client, a WARNING in any other backend (the `auto_maintain`
/// worker): no client sees a NOTICE there, and the default
/// `log_min_messages` drops it.
fn report_fallback(
    message: String,
    hint: String,
) {
    let (code, level) = if crate::pg::is_client_backend() {
        (
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            PgLogLevel::NOTICE,
        )
    } else {
        (PgSqlErrorCode::ERRCODE_WARNING, PgLogLevel::WARNING)
    };
    pg_sys::panic::ErrorReport::new(
        code,
        message,
        pgrx::function_name!(),
    )
    .set_hint(hint)
    .report(level);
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

/// Most a build holds: `maintenance_work_mem`, at most this.
const MAX_BUILD_MEMORY: u64 = 4 << 30;

fn build_memory(maintenance_work_mem: u64) -> u64 {
    maintenance_work_mem.min(MAX_BUILD_MEMORY)
}

/// Bytes of vectors a batch holds at most.
const BATCH_BYTES: u64 = 64 << 20;

/// Rows a batch holds in `memory`: at most [`BATCH_BYTES`] and a
/// quarter of `memory`, at most [`ASSIGN_BATCH_ROWS`].
fn batch_rows(
    dim: usize,
    memory: u64,
) -> usize {
    let bytes = BATCH_BYTES.min(memory / 4) / Batch::row_bytes(dim);
    usize::try_from(bytes)
        .unwrap_or(usize::MAX)
        .clamp(1, ASSIGN_BATCH_ROWS)
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: never hold the table's rows (a streamed build).
    pub(crate) static TEST_NEVER_HOLD: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the count reads this many random blocks, no more.
    pub(crate) static TEST_COUNT_BLOCKS: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the sorts' memory in bytes, in place of the share
    /// of `maintenance_work_mem`: a small one forces a sort to write
    /// its runs to disk.
    pub(crate) static TEST_SORT_MEMORY: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the bytes held rows may take, in place of half the
    /// memory: past them a held build streams.
    pub(crate) static TEST_HOLD_LIMIT: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the count's first draw of random blocks, widened
    /// as any draw is.
    pub(crate) static TEST_FIRST_DRAW: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the sample pass sees this many live rows, as if a
    /// concurrent build's table lost the others after the count.
    pub(crate) static TEST_KEEP_ROWS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: `(block, n)`: calibration reads `n` as that list
    /// page's entry count, as if the disk had changed it.
    pub(crate) static TEST_PAGE_ENTRIES: Cell<Option<(u32, u32)>> =
        const { Cell::new(None) };
}

fn never_hold() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NEVER_HOLD.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

fn test_count_blocks() -> Option<u32> {
    #[cfg(feature = "pg_test")]
    return TEST_COUNT_BLOCKS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

fn test_first_draw() -> Option<u32> {
    #[cfg(feature = "pg_test")]
    return TEST_FIRST_DRAW.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

fn test_keep_rows() -> Option<usize> {
    #[cfg(feature = "pg_test")]
    return TEST_KEEP_ROWS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

fn test_hold_limit() -> Option<u64> {
    #[cfg(feature = "pg_test")]
    return TEST_HOLD_LIMIT.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

/// Whether a table of `table_bytes` is held: its rows, twice the
/// table's bytes for a `halfvec` (`half`: batches are `f32`s), take
/// at most half the `memory`.
fn holds(
    table_bytes: u64,
    half: bool,
    memory: u64,
) -> bool {
    table_bytes * (1 + u64::from(half)) <= memory / 2
}

/// How many random blocks a count of a table of `blocks` reads
/// first: `None`, every block, for a held table or one of at most
/// [`COUNT_BLOCKS`].
fn first_draw(
    hold: bool,
    blocks: u32,
) -> Option<u32> {
    (!hold && blocks > COUNT_BLOCKS).then_some(COUNT_BLOCKS)
}

/// Most random blocks a count reads: past them it reads every block.
/// A draw is held in memory, and a scan starts at each run of it.
const MAX_DRAW: u32 = 4 * COUNT_BLOCKS;

/// After a count of `n` random blocks of `blocks`: `None` to keep
/// it, else the next draw (`Some(None)`: every block). A count that
/// looks flat (fewer than `threshold` rows, or none live) or saw
/// fewer live rows than the full k-means sample draws four times
/// the blocks, up to [`MAX_DRAW`].
fn next_draw(
    n: u32,
    blocks: u32,
    (rows, live, live_seen): (u64, u64, u64),
    threshold: u32,
) -> Option<Option<u32>> {
    let looks_flat = rows < u64::from(threshold) || live == 0;
    let enough = live_seen >= live.min(MAX_SAMPLE_SIZE as u64);
    if !looks_flat && enough {
        return None;
    }
    let more = n.saturating_mul(4);
    Some((more < blocks && more <= MAX_DRAW).then_some(more))
}

fn test_sort_memory() -> Option<u64> {
    #[cfg(feature = "pg_test")]
    return TEST_SORT_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

/// `row`'s entry, checked as every row a build reads: finite, and
/// for a live row in the precision's range; `None` for a NULL
/// vector.
fn read_row(
    row: &IndexRow<'_>,
    alive: bool,
    opts: &Options,
    index: Index,
    filter: Option<FilterKind>,
) -> Option<(BatchRow, Vec<f32>)> {
    let vector = row.vector()?;
    reject_non_finite(&vector, row.tid());
    let tid = pgrx::itemptr::item_pointer_get_both(row.tid());
    // A dead row is not refused: no scan returns it, and an older
    // snapshot can keep it after the UPDATE a refusal asks for.
    if alive {
        opts.precision.check_row(
            &vector,
            CheckedRow::Stored(tid),
            index,
            None,
        );
    }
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

/// The lists as the build wrote them: each one's pages are
/// consecutive from its head ([`write_lists`]).
struct WrittenLists<'a> {
    index: Index<'a>,
    heads: &'a [u32],
    pages: Vec<u32>,
}

impl calibrate::ListPages for WrittenLists<'_> {
    fn count(
        &self,
        list: u32,
    ) -> u32 {
        self.pages[list as usize]
    }

    fn read(
        &self,
        list: u32,
        page: u32,
        out: &mut Vec<u8>,
    ) {
        assert!(
            page < self.pages[list as usize],
            "pg_cubelet: a page past list {list}'s chain"
        );
        let block = self.heads[list as usize] + page;
        let page = self.index.read(block, buffer::Lock::Share);
        #[cfg(feature = "pg_test")]
        let at = out.len();
        out.extend_from_slice(page.contents());
        #[cfg(feature = "pg_test")]
        if let Some((torn, n)) = TEST_PAGE_ENTRIES.with(Cell::get)
            && torn == block
        {
            out[at + 4..at + 8].copy_from_slice(&n.to_le_bytes());
        }
    }

    fn corrupt(
        &self,
        list: u32,
        page: Option<u32>,
        problem: &str,
    ) -> ! {
        let head = self.heads[list as usize];
        let place = match page {
            Some(page) => format!("page at block {}", head + page),
            None => format!("pages from block {head}"),
        };
        crate::errors::corrupt_index(format!(
            "pg_cubelet: corrupt list {place} — {problem}"
        ))
        .hint(retry_hint(self.index))
        .raise()
    }
}

/// What builds `index` after its build failed: the statement that
/// made it, which the error undoes, or the rebuild, once any copy it
/// leaves is dropped. A CREATE INDEX and an ALTER TABLE that rebuilds
/// the index (after which the old one is back) look alike here: the
/// hint holds for both. So do, on a table with new storage, a REINDEX
/// and the ALTER TABLE, VACUUM FULL or CLUSTER that rewrote it. A
/// REPACK's copy goes with the error: only the statement is named.
fn retry_hint(index: Index) -> String {
    let again = "run the failed statement again";
    if index.is_repack_copy() {
        return again.to_string();
    }
    if !index.created_in_this_subxact() {
        let rebuild = Rebuild::of(index);
        let sql = match rebuild.drop_copy() {
            Some(drop) => format!("{drop}; {}", rebuild.reindex()),
            None => rebuild.reindex(),
        };
        // A REINDEX alone would not redo what rewrote the table.
        if index.table_rewritten_in_this_subxact() {
            return format!("{again} (if a REINDEX: {sql})");
        }
        return sql;
    }
    // Not its definition: a statement on the partitioned table, or an
    // ATTACH PARTITION, made it.
    if index.is_partition() {
        return again.to_string();
    }
    format!("{again} (if a CREATE INDEX: {})", index.definition())
}

/// The bytes the records' sort and the filter values' take: what
/// `memory` leaves besides `held` bytes of rows, a batch with its
/// codes and the centroids, at least 1 MB; an eighth for the values.
fn sort_memory(
    memory: u64,
    held: u64,
    batch_rows: usize,
    dim: usize,
    n_lists: usize,
    code_bytes: usize,
    has_filter: bool,
) -> (u64, u64) {
    let batch = batch_rows as u64
        * (Batch::row_bytes(dim) + code_bytes as u64 + 16);
    let centroids = (n_lists * dim * size_of::<f32>()) as u64;
    let left = memory
        .saturating_sub(held)
        .saturating_sub(batch)
        .saturating_sub(centroids)
        .max(1 << 20);
    let values = if has_filter {
        left / 8
    } else {
        0
    };
    (left - values, values)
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

/// The `ambuild` body (module docs). Returns `(heap_tuples,
/// index_tuples)` for `IndexBuildResult`.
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
) -> (f64, f64) {
    // SAFETY: `ambuild` holds the new index open and locked.
    let idx = unsafe { Index::from_raw(index) };
    // At every size, and before the heap scan: a table that builds
    // flat today becomes clustered at a later REINDEX, which would
    // fail then instead of now (`pages::max_centroid_dimension`).
    if pages::dir_entries_per_page(dim as usize) == 0 {
        crate::errors::limit(format!(
            "pg_cubelet: an index supports at most {} dimensions (a \
             centroid must fit one {}-byte page); column has {dim}",
            pages::max_centroid_dimension(),
            pg_sys::BLCKSZ,
        ))
        .hint("reduce the dimension")
        .raise();
    }

    let (rotation_rounds, bq_bits, code_bits) =
        metapage::native_codec(dim);

    // REINDEX, VACUUM FULL, CLUSTER and TRUNCATE rebuild through
    // `reindex_index`, which marks the index; CREATE INDEX does not
    // (nor ALTER TABLE .. TYPE, nor TRUNCATE of a table created in
    // the same transaction). REINDEX CONCURRENTLY builds an
    // unmarked copy, so a concurrent build that does not report
    // itself as CREATE INDEX CONCURRENTLY is a rebuild. With
    // `track_activities` off nothing is reported: the safe side,
    // as a rebuild's WARNING redacts what a non-owner sees.
    // SAFETY: what `ambuild` was handed.
    let concurrent = unsafe { (*index_info).ii_Concurrent };
    let rebuild = crate::pg::reindex_is_processing(idx.oid())
        || (concurrent
            && !crate::pg::reports_create_index_concurrently());
    if rebuild && concurrent {
        // The REINDEX trigger moves the copied index's schedule
        // to this copy (`maintain::carry`).
        crate::maintain::note_concurrent_copy(idx.oid());
    }
    // SAFETY: `ambuild` holds the table open.
    let (heap_id, owner) =
        unsafe { ((*heap).rd_id, (*(*heap).rd_rel).relowner) };

    let dim_n = dim as usize;
    let memory =
        build_memory(crate::pg::maintenance_work_mem_bytes());
    let seed = if opts.seed == 0 {
        derive_seed(idx.oid())
    } else {
        opts.seed as u64
    };
    // Worker threads for k-means and the assign/encode pass
    // (`options::build_parallelism`).
    let parallelism = crate::engine::options::build_parallelism();
    let batch_rows = batch_rows(dim_n, memory);
    let code_bytes = pages::code_bytes(dim_n);
    let has_filter = filter.is_some();
    // A NULL vector is skipped: nothing to score it against. A NULL
    // filter value is indexed (unfiltered scans return the row) and
    // never matches (`fnull`).
    let filter_kind = filter.as_ref().map(|f| f.kind);
    let scan =
        |range: ScanRange,
         each: &mut dyn FnMut(IndexRow<'_>, bool)| {
            // SAFETY: what `ambuild` was handed.
            unsafe {
                super::heap::build_scan(
                    heap,
                    index,
                    index_info,
                    filter_kind,
                    half,
                    range,
                    each,
                );
            }
        };
    let read = |row: &IndexRow<'_>, alive: bool| {
        read_row(row, alive, opts, idx, filter_kind)
    };
    let mut phases = Phases::start();

    // Count: rows with a vector and live rows, from every block or
    // from random ones; a table that fits half the memory is read
    // and held here, and never read again.
    // SAFETY: `ambuild` holds the table open and locked.
    let table_bytes = unsafe { crate::pg::table_bytes(heap) };
    // SAFETY: as above.
    let blocks = unsafe { crate::pg::heap_blocks(heap) };
    let hold = !never_hold() && holds(table_bytes, half, memory);
    let mut draw = test_count_blocks()
        .or(test_first_draw())
        .or(first_draw(hold, blocks));
    let (count, count_blocks, held, rows, live) = loop {
        let chosen = draw
            .filter(|&n| n < blocks)
            .map(|n| draw_blocks(blocks, n, seed));
        let mut count = Count::default();
        // Rows of some blocks are no table to build from.
        let mut held = (hold && chosen.is_none()).then(|| {
            let limit = test_hold_limit().unwrap_or(memory / 2);
            HeldRows::new(dim_n, batch_rows, limit)
        });
        // A held table is not read again.
        let progress = held.is_some();
        let mut each = |row: IndexRow<'_>, alive: bool| {
            if !row.has_vector() {
                return;
            }
            count.add(alive);
            if count.rows_seen.is_multiple_of(SCAN_SAMPLE_ROWS as u64)
            {
                phases.sample();
            }
            if let Some(rows) = held.as_mut() {
                let (entry, vector) =
                    read(&row, alive).expect("a row with a vector");
                if !rows.push(entry, &vector) {
                    held = None;
                }
            }
        };
        match &chosen {
            None => scan(ScanRange::InOrder { progress }, &mut each),
            Some(chosen) => {
                for (i, (start, count)) in
                    runs(chosen).into_iter().enumerate()
                {
                    let first = i == 0;
                    scan(
                        ScanRange::Blocks {
                            start,
                            count,
                            first,
                        },
                        &mut each,
                    );
                    check_for_interrupts();
                }
            }
        }
        let read_blocks =
            chosen.as_ref().map_or(blocks, |c| c.len() as u32);
        let (rows, live) = count.table(read_blocks, blocks);
        let next = match (&chosen, draw) {
            (Some(_), Some(n)) if test_count_blocks().is_none() => {
                next_draw(
                    n,
                    blocks,
                    (rows, live, count.live_seen),
                    opts.small_n_threshold,
                )
            }
            _ => None,
        };
        match next {
            Some(more) => draw = more,
            None => break (count, chosen, held, rows, live),
        }
    };
    phases.end("count");
    debug1!(
        "pg_cubelet: build count read {} of {blocks} blocks",
        count_blocks.as_ref().map_or(blocks, |c| c.len() as u32)
    );
    match &held {
        Some(rows) => debug1!(
            "pg_cubelet: build holds the table's rows ({} bytes)",
            rows.bytes()
        ),
        None => debug1!("pg_cubelet: build streams the table's rows"),
    }

    let counted = if count_blocks.is_none() {
        RowCount::Exact
    } else {
        RowCount::Estimate
    };
    check_rows(rows, counted);
    let is_flat = rows == 0
        || rows < u64::from(opts.small_n_threshold)
        || live == 0;
    let (filter_kind, filter_heap_attnum) = match &filter {
        Some(f) => (f.kind, f.heap_attnum),
        None => (FilterKind::None, 0),
    };
    if is_flat && opts.calibration_queries.is_some() && !rebuild {
        let why = if rows > 0 && live == 0 {
            format!("none of the table's {rows} rows is live")
        } else {
            format!(
                "{rows} rows, fewer than small_n_threshold = {}",
                opts.small_n_threshold
            )
        };
        notice!(
            "pg_cubelet: calibration_queries is not used: the index \
             is flat ({why})"
        );
    }
    let calibrating = !is_flat && live >= calibrate::MIN_ROWS as u64;
    // Before k-means, so a table of queries that cannot be used fails
    // a CREATE INDEX early.
    let (drawn, queries_source) = if !calibrating {
        if !is_flat && opts.calibration_queries.is_some() && !rebuild
        {
            notice!(
                "pg_cubelet: calibration_queries is not used: \
                 calibrating needs at least {} live rows, the table \
                 has {live}",
                calibrate::MIN_ROWS
            );
        }
        (None, QueriesSource::Rows)
    } else {
        let draw = calibration_queries::draw(
            opts.calibration_queries.as_deref(),
            heap_id,
            owner,
            heap_attnum,
            dim,
            seed,
            calibrate::query_sample_size(live as usize),
            rebuild,
        );
        let source = draw.source();
        (draw.into_drawn(), source)
    };

    // Sample, then k-means.
    let mut is_flat = is_flat;
    let mut found: Vec<(calibrate::Tid, Vec<f32>)> = Vec::new();
    let km = if is_flat {
        None
    } else {
        let n_lists = if opts.n_lists == 0 {
            kmeans::default_n_lists(rows as usize)
        } else {
            opts.n_lists
        };
        let held_as = opts.precision.held(half);
        let seen = count.live_seen as usize;
        let want = kmeans::sample_size(
            seen,
            n_lists,
            dim_n,
            held_as.component_bytes(),
            memory,
        );
        let full = seen.min(MAX_SAMPLE_SIZE);
        if want < full {
            report_small_sample(
                want,
                full,
                memory,
                n_lists,
                dim_n,
                held_as.component_bytes(),
                idx,
            );
        }
        let (places, rng) = kmeans::draw_sample(seen, want, seed);
        let query_rows = if calibrating && drawn.is_none() {
            let n = calibrate::sample_size(live as usize).min(seen);
            calibrate::sample_rows(seen, n, seed)
        } else {
            Vec::new()
        };
        let mut sampler =
            Sampler::new(places, query_rows, held_as, dim_n);
        let keep = test_keep_rows().unwrap_or(usize::MAX);
        let mut offered = 0usize;
        match &held {
            Some(held) => {
                for batch in held.batches() {
                    for (row, v) in
                        batch.rows().iter().zip(batch.vectors())
                    {
                        if row.alive && offered < keep {
                            offered += 1;
                            sampler.offer(row.tid, || v.to_vec());
                        }
                    }
                }
            }
            None => {
                let mut each = |row: IndexRow<'_>, alive: bool| {
                    if offered >= keep || !alive || !row.has_vector()
                    {
                        return;
                    }
                    offered += 1;
                    if offered.is_multiple_of(SCAN_SAMPLE_ROWS) {
                        phases.sample();
                    }
                    let tid = pgrx::itemptr::item_pointer_get_both(
                        row.tid(),
                    );
                    sampler.offer(tid, || {
                        read(&row, true)
                            .expect("a row with a vector")
                            .1
                    });
                };
                match &count_blocks {
                    None => scan(
                        ScanRange::InOrder { progress: false },
                        &mut each,
                    ),
                    Some(chosen) => {
                        for (i, (start, count)) in
                            runs(chosen).into_iter().enumerate()
                        {
                            let first = i == 0;
                            scan(
                                ScanRange::Blocks {
                                    start,
                                    count,
                                    first,
                                },
                                &mut each,
                            );
                            check_for_interrupts();
                        }
                    }
                }
            }
        }
        let (sample, rows_found) = sampler.finish();
        found = rows_found;
        phases.end("sample");
        if sample.rows() == 0 {
            // A concurrent build's table lost every row.
            let lost = if drawn.is_some() {
                ", and calibration_queries is not used"
            } else {
                ""
            };
            report_fallback(
                format!(
                    "pg_cubelet: the index is flat: the {seen} live \
                     rows counted were gone when the build sampled \
                     them{lost}"
                ),
                format!(
                    "once the table has its rows: {}",
                    Rebuild::of(idx).reindex()
                ),
            );
            is_flat = true;
            None
        } else {
            let km = KMeans::train_sample(
                &sample,
                dim_n,
                n_lists,
                metric,
                rng,
                parallelism,
            );
            drop(sample);
            phases.end("kmeans");
            Some(km)
        }
    };
    let km = km.unwrap_or_else(|| KMeans {
        centroids: vec![vec![0.0; dim_n]],
    });
    let n_lists = km.centroids.len();

    let queries: Vec<calibrate::Query> = match &drawn {
        Some(drawn) => {
            let vectors: Vec<&[f32]> =
                drawn.vectors().iter().map(Vec::as_slice).collect();
            calibrate::external_queries(&vectors)
        }
        None => found
            .iter()
            .map(|(tid, vector)| calibrate::Query {
                vector,
                leave_out: Some(*tid),
            })
            .collect(),
    };
    let calibrate_now = calibrating
        && !is_flat
        && queries.len() >= calibrate::MIN_SAMPLES;
    let fallback = if !is_flat
        && rows >= calibrate::MIN_ROWS as u64
        && !calibrate_now
    {
        // SAFETY: plain backend state.
        let block = unsafe { pg_sys::IsTransactionBlock() };
        let hint = vacuum_hint(
            block,
            &idx.table_sql_name(),
            &Rebuild::of(idx).reindex(),
        );
        // `calibration_queries::draw` refuses fewer than
        // `MIN_SAMPLES`: only row queries fall short.
        let message = if live < calibrate::MIN_ROWS as u64 {
            format!(
                "pg_cubelet: not calibrated: {live} of the table's \
                 {rows} rows are live, {} needed; the rest are dead \
                 (updated or deleted, not yet vacuumed), and the \
                 index takes the uncalibrated defaults",
                calibrate::MIN_ROWS
            )
        } else {
            format!(
                "pg_cubelet: not calibrated: {} of {} sample rows \
                 were still live when the build read them, {} \
                 needed, and the index takes the uncalibrated \
                 defaults",
                queries.len(),
                calibrate::sample_size(live as usize),
                calibrate::MIN_SAMPLES
            )
        };
        report_fallback(message, hint);
        Fallback::TooFewLive
    } else {
        Fallback::None
    };

    // Scan: assign and encode every row, live rows into the exact
    // pass, every record into the sort.
    let rotation = Rotation::new(seed, dim_n);
    let pass_queries: &[calibrate::Query] = if calibrate_now {
        &queries
    } else {
        &[]
    };
    let mut pass =
        calibrate::ExactPass::new(metric, pass_queries, parallelism);
    let held_bytes = held.as_ref().map_or(0, HeldRows::bytes);
    let (records_memory, values_memory) = sort_memory(
        memory, held_bytes, batch_rows, dim_n, n_lists, code_bytes,
        has_filter,
    );
    let mut records = Records::new(
        code_bytes,
        has_filter,
        test_sort_memory().unwrap_or(records_memory),
    );
    let mut values = has_filter.then(|| {
        Values::new(test_sort_memory().unwrap_or(values_memory))
    });
    let mut counts = vec![0u32; n_lists];
    let mut nulls = 0u32;
    let mut total = 0u64;
    let mut process = |batch: &Batch| {
        if batch.is_empty() {
            return;
        }
        total += batch.len() as u64;
        check_rows(total, RowCount::SoFar);
        let vectors = batch.vectors();
        let a = assign_rows_parallel(
            &vectors,
            &km,
            &rotation,
            metric,
            parallelism,
        );
        if calibrate_now {
            let (mut live_vectors, mut live_rows) =
                (Vec::new(), Vec::new());
            for (i, row) in batch.rows().iter().enumerate() {
                if row.alive {
                    live_vectors.push(vectors[i]);
                    live_rows.push((row.tid, a.cluster[i]));
                }
            }
            pass.feed(&live_vectors, &live_rows);
        }
        for &c in &a.cluster {
            counts[c as usize] += 1;
        }
        records.put(batch.rows().iter().enumerate().map(|(i, r)| {
            (
                a.cluster[i],
                ListRecord {
                    code: Cow::Borrowed(
                        &a.codes
                            [i * code_bytes..(i + 1) * code_bytes],
                    ),
                    rnorm: a.rnorm[i],
                    dot: a.dot[i],
                    rc: a.rc[i],
                    tid: r.tid,
                    fval: r.fval,
                    fnull: r.fnull,
                },
            )
        }));
        if let Some(values) = values.as_mut() {
            nulls += batch.rows().iter().filter(|r| r.fnull).count()
                as u32;
            values.put(
                batch
                    .rows()
                    .iter()
                    .filter(|r| !r.fnull)
                    .map(|r| r.fval),
            );
        }
        // On the caller's thread: the workers have joined.
        check_for_interrupts();
        phases.sample();
    };
    match &held {
        Some(held) => {
            for batch in held.batches() {
                process(batch);
            }
        }
        None => {
            let mut batch = Batch::with_capacity(dim_n, batch_rows);
            scan(ScanRange::Table, &mut |row, alive| {
                if let Some((entry, vector)) = read(&row, alive) {
                    batch.push(entry, &vector);
                    if batch.len() >= batch_rows {
                        process(&batch);
                        batch.clear();
                    }
                }
            });
            process(&batch);
        }
    }
    drop(held);
    phases.end("scan");

    // Write: the metapage (uncalibrated), the stats page, the
    // directory, then each list's pages in sort order.
    records.finish();
    match records.on_disk() {
        Some(kb) => debug1!(
            "pg_cubelet: build sort: {} records, {kb} kB on disk",
            records.count()
        ),
        None => debug1!(
            "pg_cubelet: build sort: {} records in memory",
            records.count()
        ),
    }
    // The stats page sits at block 1, shifting the directory and
    // every list head by `stats_pages`.
    let stats_pages = has_filter as usize;
    let dir_start = 1 + stats_pages as u32;
    let d_pages = pages::dir_page_count(n_lists, dim_n);
    let mut list_heads = vec![INVALID_BLOCK; n_lists];
    let mut list_pages = vec![0u32; n_lists];
    let mut next_block: u32 = dir_start + d_pages as u32;
    // A flat index's one chain has a head even when empty.
    let min_pages = is_flat as usize;
    for (i, &count) in counts.iter().enumerate() {
        let pc = pages::list_page_count(
            count as usize,
            code_bytes,
            has_filter,
        )
        .max(min_pages);
        if pc > 0 {
            list_heads[i] = next_block;
            list_pages[i] = pc as u32;
            next_block += pc as u32;
        }
    }
    let mut meta = MetaPage {
        tag: metapage::Stored::CURRENT.tag(),
        metric,
        is_flat,
        heap_attnum,
        dim,
        n_lists: n_lists as u32,
        format: metapage::FORMAT_VERSION,
        layout: metapage::LAYOUT_VERSION,
        rotation_rounds,
        bq_bits,
        code_bits,
        rescore_multiplier: opts.rescore_multiplier,
        small_n_threshold: opts.small_n_threshold,
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_queries: QueriesSource::Rows,
        calib_fallback: fallback,
        target_recall: if is_flat {
            0.0
        } else {
            opts.target_recall as f32
        },
        total_vectors: total as u32,
        seed,
        centroid_dir_start: dir_start,
        filter_kind,
        filter_heap_attnum,
        stats_start: if has_filter {
            1
        } else {
            INVALID_BLOCK
        },
        inserted_since_build: 0,
        precision: Some(opts.precision),
    };
    metapage::write(idx, &meta);
    if let Some(mut values) = values {
        values.finish();
        let stats = FilterStats::from_sorted(
            std::iter::from_fn(|| values.next()),
            nulls,
        );
        write_page(idx, &stats.page_body());
    }
    write_dir_pages(
        idx,
        dim_n,
        &km.centroids,
        &list_heads,
        &counts,
        d_pages,
        dir_start,
    );
    write_lists(
        idx,
        &mut records,
        &list_heads,
        &counts,
        code_bytes,
        has_filter,
        &list_pages,
    );
    drop(records);
    phases.end("write");

    // Calibrate on the written lists, then write the metapage
    // again.
    if calibrate_now {
        let started = std::time::Instant::now();
        let written = WrittenLists {
            index: idx,
            heads: &list_heads,
            pages: list_pages,
        };
        let built = calibrate::Built {
            metric,
            seed,
            kernel: super::scan::kernel_for_scan(),
            dim: dim_n,
            has_filter,
            centroids: &km.centroids,
            counts: &counts,
            pages: &written,
        };
        let pinned_pool = (opts.rescore_multiplier > 0)
            .then(|| opts.rescore_multiplier * ASSUMED_TOP_K as u32);
        let settings = calibrate::Settings {
            target: opts.target_recall,
            pinned_pool,
            workers: parallelism,
        };
        let interrupt = || {
            check_for_interrupts();
            phases.sample();
        };
        let outcome = calibrate::calibrate(
            &built,
            &settings,
            &queries,
            pass.finish(),
            &interrupt,
        );
        report_calibration(
            &outcome,
            opts,
            n_lists,
            drawn.as_ref(),
            pinned_pool.is_some(),
            started.elapsed().as_secs_f64(),
        );
        meta.calib_nprobe = outcome.nprobe;
        meta.calib_pool = outcome.pool;
        meta.calib_samples = outcome.samples;
        meta.calib_reached = outcome.reached;
        meta.calib_recall = outcome.recall as f32;
        meta.calib_queries = queries_source;
        metapage::rewrite(idx, &meta);
        phases.end("calibrate");
    }
    phases.report();

    (total as f64, total as f64)
}

/// Says that k-means trained on fewer rows than the full sample, to
/// fit `memory`, and what setting trains on them all.
// one arg per sizing input
#[allow(clippy::too_many_arguments)]
fn report_small_sample(
    want: usize,
    full: usize,
    memory: u64,
    n_lists: u32,
    dim: usize,
    component_bytes: usize,
    index: Index,
) {
    const MB: u64 = 1 << 20;
    let lists = (n_lists as usize).clamp(1, full.max(1));
    let need = kmeans::scratch_bytes(lists, dim)
        + full as u64 * kmeans::bytes_per_row(dim, component_bytes);
    let hint = small_sample_hint(
        full,
        need,
        memory,
        crate::pg::is_client_backend(),
        &Rebuild::of(index).reindex(),
    );
    report_fallback(
        format!(
            "pg_cubelet: k-means trained on {want} rows, not {full}, \
             to fit maintenance_work_mem ({} MB)",
            memory / MB
        ),
        hint,
    );
}

/// What trains k-means on all `full` rows, which need `need` bytes,
/// past a build's `memory`. No session's SET reaches a build that is
/// no `client`'s (the `auto_maintain` worker's).
fn small_sample_hint(
    full: usize,
    need: u64,
    memory: u64,
    client: bool,
    reindex: &str,
) -> String {
    const MB: u64 = 1 << 20;
    let set = |value: String| {
        let set = format!("SET maintenance_work_mem = '{value}'");
        if client {
            format!("{set}; ")
        } else {
            // A session open since before may not have it yet.
            format!(
                "ALTER SYSTEM {set}; SELECT pg_reload_conf(); then, \
                 in a new session: "
            )
        }
    };
    if need <= MAX_BUILD_MEMORY {
        format!(
            "to train on all {full}: {}{reindex}",
            set(format!("{}MB", need.div_ceil(MB)))
        )
    } else if memory < MAX_BUILD_MEMORY {
        format!(
            "to train on more, up to the 4 GB a build uses: {}\
             {reindex}",
            set("4GB".to_string())
        )
    } else {
        "a build uses at most 4 GB".to_string()
    }
}

/// Says what calibration chose in a NOTICE.
fn report_calibration(
    outcome: &calibrate::Outcome,
    opts: &Options,
    n_lists: usize,
    drawn: Option<&Drawn>,
    pinned: bool,
    seconds: f64,
) {
    let target = opts.target_recall;
    let sample = match drawn {
        Some(drawn) => {
            format!(
                "{} queries of {}",
                outcome.samples,
                drawn.table()
            )
        }
        None => format!("{} sample queries", outcome.samples),
    };
    if outcome.reached {
        notice!(
            "pg_cubelet: calibrated for recall@10 {target}: probing \
             {} of {n_lists} lists and rescoring {} rows reached \
             {:.3} on {sample} ({seconds:.2} s)",
            outcome.nprobe,
            outcome.pool,
            outcome.recall
        );
    } else {
        let hint = if pinned {
            "rescore_multiplier pins the pool: unset it to let the \
             build raise the pool, or lower target_recall"
        } else {
            "lower target_recall, or set cubelet.scan_fraction and \
             cubelet.rescore_multiplier by hand"
        };
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "pg_cubelet: recall@10 {target} not reached on \
                 {sample}: the best pair, probing {} of {n_lists} \
                 lists and rescoring {} rows, reached {:.3} \
                 ({seconds:.2} s)",
                outcome.nprobe, outcome.pool, outcome.recall
            ),
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    }
}

/// Writes each list's chain from `records`, which come list by list
/// (`counts[l]` for list `l`), `lengths[l]` pages from `heads[l]`:
/// the pages the directory names and calibration reads.
fn write_lists(
    index: Index,
    records: &mut Records,
    heads: &[u32],
    counts: &[u32],
    code_bytes: usize,
    has_filter: bool,
    lengths: &[u32],
) {
    let capacity =
        pages::list_entries_per_page(code_bytes, has_filter);
    for (list, (&head, &count)) in
        heads.iter().zip(counts).enumerate()
    {
        if head == INVALID_BLOCK {
            continue;
        }
        let count = count as usize;
        let n_pages = lengths[list] as usize;
        for page in 0..n_pages {
            check_for_interrupts();
            let n =
                capacity.min(count.saturating_sub(page * capacity));
            let mut body =
                ListBody::with_capacity(has_filter, code_bytes, n);
            for _ in 0..n {
                let Some((at, record)) = records.next() else {
                    // internal: the sort holds `counts`' records.
                    pgrx::error!(
                        "pg_cubelet: the build's sort ended inside \
                         list {list}"
                    );
                };
                if at as usize != list {
                    // internal: the sort orders by list.
                    pgrx::error!(
                        "pg_cubelet: the build's sort gave list {at} \
                         inside list {list}"
                    );
                }
                body.push(&record);
            }
            // The list's pages are sequential from `head` (module
            // docs), so the next block is arithmetic.
            let next = if page + 1 < n_pages {
                head + page as u32 + 1
            } else {
                INVALID_BLOCK
            };
            write_page(index, &body.finish(next));
        }
    }
    if records.next().is_some() {
        // internal: `counts` sum the records put.
        pgrx::error!(
            "pg_cubelet: the build's sort holds more records"
        );
    }
}

/// The SQL that clears dead rows and calibrates on the rest: they
/// are removable once older transactions end, and this one if
/// `block` (a transaction block).
fn vacuum_hint(
    block: bool,
    table: &str,
    reindex: &str,
) -> String {
    let after = if block {
        "after COMMIT, once older transactions end"
    } else {
        "once older transactions end"
    };
    format!("{after}: VACUUM {table}; {reindex}")
}

/// A batch's final-centroid assignments and RaBitQ codes, in the
/// batch's row order.
struct Assigned {
    cluster: Vec<u32>,
    /// `code_bytes` per row: the code's words, little-endian (the
    /// on-disk form).
    codes: Vec<u8>,
    rnorm: Vec<f32>,
    dot: Vec<f32>,
    rc: Vec<f32>,
}

impl Assigned {
    fn with_capacity(
        rows: usize,
        code_bytes: usize,
    ) -> Assigned {
        Assigned {
            cluster: Vec::with_capacity(rows),
            codes: Vec::with_capacity(rows * code_bytes),
            rnorm: Vec::with_capacity(rows),
            dot: Vec::with_capacity(rows),
            rc: Vec::with_capacity(rows),
        }
    }

    fn append(
        &mut self,
        mut other: Assigned,
    ) {
        self.cluster.append(&mut other.cluster);
        self.codes.append(&mut other.codes);
        self.rnorm.append(&mut other.rnorm);
        self.dot.append(&mut other.dot);
        self.rc.append(&mut other.rc);
    }
}

/// One worker's share: `rows` assigned to their nearest centroid
/// ([`KMeans::assign_rows`]) and encoded against it, with one
/// [`EncodeScratch`] and one [`Code`] for the whole chunk. A cosine
/// index encodes the unit vector (`x / |x|`); the assignment itself
/// uses the stored vector, by [`Metric::partition`].
fn assign_chunk(
    rows: &[&[f32]],
    km: &KMeans,
    rotation: &Rotation,
    metric: Metric,
) -> Assigned {
    let mut out = Assigned::with_capacity(
        rows.len(),
        pages::code_bytes(rotation.dim()),
    );
    let mut scratch = EncodeScratch::default();
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    let mut unit = Vec::new();
    let mut clusters = vec![0usize; rows.len()];
    km.assign_rows(rows, metric, &mut clusters);
    for (&row, &cluster) in rows.iter().zip(&clusters) {
        let x: &[f32] = if metric == Metric::Cosine {
            normalise_into(row, &mut unit);
            &unit
        } else {
            row
        };
        rabitq::encode_into(
            rotation,
            x,
            &km.centroids[cluster],
            &mut scratch,
            &mut code,
        );
        out.cluster.push(cluster as u32);
        for word in &code.bits {
            out.codes.extend_from_slice(&word.to_le_bytes());
        }
        out.rnorm.push(code.rnorm);
        out.dot.push(code.dot);
        out.rc.push(code.rc);
    }
    out
}

/// Assigns and encodes a batch of rows. No reduction, so no fixed
/// chunk order is needed: row `i`'s result is the same on any thread.
/// The result keeps `vectors`' order for the caller's positional
/// zip.
fn assign_rows_parallel(
    vectors: &[&[f32]],
    km: &KMeans,
    rotation: &Rotation,
    metric: Metric,
    parallelism: usize,
) -> Assigned {
    if parallelism <= 1 || vectors.is_empty() {
        return assign_chunk(vectors, km, rotation, metric);
    }

    let workers = parallelism.min(vectors.len()).max(1);
    let chunk_len = vectors.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = vectors
            .chunks(chunk_len)
            .map(|chunk| {
                scope.spawn(move || {
                    assign_chunk(chunk, km, rotation, metric)
                })
            })
            .collect();
        // Ascending chunk order: `vectors`' row order.
        let mut all = Assigned::with_capacity(
            vectors.len(),
            pages::code_bytes(rotation.dim()),
        );
        for handle in handles {
            all.append(handle.join().expect(
                "pg_cubelet: build-assign worker thread panicked",
            ));
        }
        all
    })
}

/// Writes the `d_pages`-page centroid directory (blocks
/// `dir_start..dir_start + d_pages`).
fn write_dir_pages(
    index: Index,
    dim: usize,
    centroids: &[Vec<f32>],
    list_heads: &[u32],
    list_counts: &[u32],
    d_pages: usize,
    dir_start: u32,
) {
    let capacity = pages::dir_entries_per_page(dim);
    let n_lists = centroids.len();

    for page_idx in 0..d_pages {
        let start = page_idx * capacity;
        let end = (start + capacity).min(n_lists);
        let next = if page_idx + 1 < d_pages {
            dir_start + page_idx as u32 + 1
        } else {
            INVALID_BLOCK
        };

        let mut body = Vec::with_capacity(
            pages::DIR_HEADER_SIZE
                + (end - start) * pages::dir_entry_size(dim),
        );
        body.extend_from_slice(&next.to_le_bytes());
        body.extend_from_slice(&((end - start) as u32).to_le_bytes());
        for i in start..end {
            for &f in &centroids[i] {
                body.extend_from_slice(&f.to_le_bytes());
            }
            body.extend_from_slice(&list_heads[i].to_le_bytes());
            body.extend_from_slice(&list_counts[i].to_le_bytes());
        }

        write_page(index, &body);
    }
}

/// Appends a page holding `body` as one full-image record.
/// `next_block` is already in `body` (blocks are sequential), so no
/// page is written twice.
fn write_page(
    index: Index,
    body: &[u8],
) {
    // SAFETY: only `ambuild` writes pages here, to a new relation
    // no other backend writes until the build marks it ready
    // (`buffer::Index::extend_unshared`).
    let mut page = unsafe { index.extend_unshared() };
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(body)
    });
}

/// TEST-ONLY: overwrites directory entry `entry_idx`'s centroid and
/// list head and invalidates the relcache. Synthesizes an empty list
/// whose centroid is strictly nearest to a query, which k-means does
/// not produce reliably. `head = INVALID_BLOCK` orphans the entry's
/// records: callers must not assert on them.
#[cfg(feature = "pg_test")]
pub(crate) fn test_overwrite_directory_entry(
    index: Index,
    meta: &MetaPage,
    entry_idx: usize,
    centroid: &[f32],
    list_head: u32,
) {
    assert!(
        !meta.is_flat,
        "directory surgery needs a clustered index"
    );
    assert_eq!(
        centroid.len(),
        meta.dim as usize,
        "centroid dim mismatch"
    );
    let dim = meta.dim as usize;
    let capacity = pages::dir_entries_per_page(dim);
    let block =
        meta.centroid_dir_start + (entry_idx / capacity) as u32;
    let offset = pages::DIR_HEADER_SIZE
        + (entry_idx % capacity) * pages::dir_entry_size(dim);
    let mut page = index.read(block, buffer::Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        let contents = image.contents_mut();
        for (i, &f) in centroid.iter().enumerate() {
            let at = offset + i * 4;
            contents[at..at + 4].copy_from_slice(&f.to_le_bytes());
        }
        let at = offset + dim * 4;
        contents[at..at + 4]
            .copy_from_slice(&list_head.to_le_bytes());
    });
    drop(page);
    index.invalidate_relcache();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hint waits for COMMIT inside a transaction block, and
    /// only for older transactions outside one.
    #[test]
    fn the_vacuum_hint_waits_for_the_commit_in_a_block() {
        assert_eq!(
            vacuum_hint(true, "s.t", "REINDEX INDEX s.i"),
            "after COMMIT, once older transactions end: VACUUM s.t; \
             REINDEX INDEX s.i"
        );
        assert_eq!(
            vacuum_hint(false, "s.t", "REINDEX INDEX s.i"),
            "once older transactions end: VACUUM s.t; REINDEX INDEX \
             s.i"
        );
    }

    #[test]
    fn a_phase_line_splits_into_its_phases_with_rss_present() {
        let phases = Phases {
            last: std::time::Instant::now(),
            peak: Cell::new(None),
            done: ["scan", "kmeans", "write"]
                .into_iter()
                .map(|name| PhaseTime {
                    name,
                    seconds: 1.5,
                    rss: Some((1_000_000_000, 2_000_000_000)),
                })
                .collect(),
        };
        let line = phases.line();
        let names: Vec<&str> = line
            .split(", ")
            .map(|part| part.split(' ').next().unwrap())
            .collect();
        assert_eq!(names, ["scan", "kmeans", "write"], "{line}");
        assert!(
            line.starts_with(
                "scan 1.50 s (RssAnon 1.00 GB; peak 2.00"
            ),
            "{line}"
        );
    }

    #[test]
    fn reads_a_status_field_in_bytes() {
        let status = concat!(
            "RssAnon:       131072 kB\n",
            "RssFile:         1000 kB\n",
        );
        assert_eq!(
            status_kb(status, "RssAnon:"),
            Some(131_072 * 1024)
        );
        assert_eq!(status_kb("RssFile: 1 kB\n", "RssAnon:"), None);
    }

    /// A held table is counted whole, a streamed one from random
    /// blocks past `COUNT_BLOCKS`.
    #[test]
    fn a_count_draws_blocks_only_of_a_large_streamed_table() {
        let max = COUNT_BLOCKS;
        for (hold, blocks, want) in [
            (false, 0, None),
            (false, max, None),
            (false, max + 1, Some(max)),
            (false, u32::MAX, Some(max)),
            (true, max + 1, None),
        ] {
            assert_eq!(first_draw(hold, blocks), want, "{blocks}");
        }
    }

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

    /// A table is held up to half the memory, a `halfvec` one up to
    /// a quarter.
    #[test]
    fn a_table_is_held_up_to_half_the_memory() {
        assert!(holds(500, false, 1_000));
        assert!(!holds(501, false, 1_000));
        assert!(holds(250, true, 1_000));
        assert!(!holds(251, true, 1_000));
    }

    /// A random count widens fourfold while it looks flat or saw
    /// fewer live rows than the sample, up to every block.
    #[test]
    fn a_count_widens_until_it_sees_the_sample() {
        let enough = (500_000, 400_000, 100_000);
        assert_eq!(next_draw(10, 1_000, enough, 10_000), None);
        // Too few live rows seen.
        let short = (500_000, 400_000, 99_999);
        assert_eq!(
            next_draw(10, 1_000, short, 10_000),
            Some(Some(40))
        );
        // Flat-looking: below the threshold, or nothing live.
        let small = (9_999, 9_999, 9_999);
        assert_eq!(
            next_draw(10, 1_000, small, 10_000),
            Some(Some(40))
        );
        let dead = (500_000, 0, 0);
        assert_eq!(
            next_draw(10, 1_000, dead, 10_000),
            Some(Some(40))
        );
        // Four times past the table: every block.
        assert_eq!(next_draw(250, 1_000, short, 10_000), Some(None));
        // Past the most blocks drawn: every block.
        let max = u32::MAX;
        assert_eq!(
            next_draw(COUNT_BLOCKS, max, short, 10_000),
            Some(Some(MAX_DRAW))
        );
        assert_eq!(
            next_draw(MAX_DRAW, max, short, 10_000),
            Some(None)
        );
        // A table below the sample: every live row is enough.
        let few = (50_000, 30_000, 30_000);
        assert_eq!(next_draw(10, 1_000, few, 10_000), None);
    }

    /// The hint for a shrunk sample: the MB that fits, else 4 GB,
    /// else nothing to set.
    #[test]
    fn a_small_sample_hint_names_what_fits() {
        let mb = 1u64 << 20;
        let r = "REINDEX INDEX i";
        assert_eq!(
            small_sample_hint(9, 300 * mb + 1, 64 * mb, true, r),
            "to train on all 9: SET maintenance_work_mem = '301MB'; \
             REINDEX INDEX i"
        );
        // The worker's.
        assert_eq!(
            small_sample_hint(9, 300 * mb + 1, 64 * mb, false, r),
            "to train on all 9: ALTER SYSTEM SET \
             maintenance_work_mem = '301MB'; SELECT \
             pg_reload_conf(); then, in a new session: REINDEX \
             INDEX i"
        );
        let wide = 5u64 << 30;
        assert_eq!(
            small_sample_hint(9, wide, 64 * mb, true, r),
            "to train on more, up to the 4 GB a build uses: SET \
             maintenance_work_mem = '4GB'; REINDEX INDEX i"
        );
        assert_eq!(
            small_sample_hint(9, wide, 4 << 30, true, r),
            "a build uses at most 4 GB"
        );
    }

    /// A build holds `maintenance_work_mem`, at most 4 GB.
    #[test]
    fn a_build_holds_at_most_four_gigabytes() {
        assert_eq!(build_memory(64 << 20), 64 << 20);
        assert_eq!(build_memory(8 << 30), 4 << 30);
    }

    /// The sorts take what the rest of the build leaves of the
    /// memory, at least 1 MB, an eighth of it for filter values.
    #[test]
    fn the_sorts_fit_what_the_build_leaves() {
        let mb = 1u64 << 20;
        // A batch of 1,000 rows and 100 centroids at 768-d.
        let rest = 1_000 * (3_096 + 96 + 16) + 100 * 768 * 4;
        assert_eq!(Batch::row_bytes(768), 3_096);
        for held in [0, 20 * mb] {
            let (records, values) =
                sort_memory(64 * mb, held, 1_000, 768, 100, 96, true);
            assert_eq!(records + values + held + rest, 64 * mb);
            assert_eq!(values, (records + values) / 8);
            assert_eq!(
                sort_memory(
                    64 * mb,
                    held,
                    1_000,
                    768,
                    100,
                    96,
                    false
                ),
                (records + values, 0)
            );
        }
        // Nothing left: the floor.
        assert_eq!(
            sort_memory(mb, mb, 1_000, 768, 100, 96, true),
            (mb - mb / 8, mb / 8)
        );
    }

    /// A batch holds at most 64 MB of vectors and a quarter of the
    /// memory, at least a row, at most 65,536 rows.
    #[test]
    fn a_batch_fits_its_share_of_the_memory() {
        assert_eq!(batch_rows(768, 4 << 30), (64 << 20) / 3_096);
        assert_eq!(batch_rows(768, 64 << 20), (16 << 20) / 3_096);
        assert_eq!(batch_rows(2, 4 << 30), ASSIGN_BATCH_ROWS);
        assert_eq!(batch_rows(1 << 24, 0), 1);
    }
}
