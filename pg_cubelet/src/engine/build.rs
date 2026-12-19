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
//! The build holds at most `cubelet.build_work_mem`
//! ([`build_memory`]), unless k-means' least batch takes more
//! ([`kmeans::MIN_ROWS_PER_LIST`]; beside it the sample's draw
//! and sort, [`batch_memory`]), and streams the rest through
//! external sorts: the k-means sample past its first batch
//! ([`SampleRows`]), then the records ([`Records`]). It runs in
//! phases, each logged at `DEBUG1` with its wall time ([`Phases`]):
//! `count` (rows and live rows, from every block or random ones; a
//! table that fits half the memory is held here), `sample` (the
//! k-means and calibration rows, by place among the live rows),
//! `kmeans` (a batch of the sample at a time), `scan` (assign and
//! encode every row into the sort), `write` (the pages above, in
//! sort order) and `calibrate` (on the written lists; the metapage
//! is written again last). A flat build runs `count`, `scan` and
//! `write`.

use std::borrow::Cow;
use std::cell::Cell;
use std::thread;

use pgrx::prelude::*;

use super::{
    calibrate,
    kmeans::{self, KMeans, MAX_BATCH_ROWS},
    filter::FilterKind,
    heap::{IndexRow, ScanRange},
    metapage::{
        self, Fallback, INVALID_BLOCK, MetaPage, QueriesSource,
    },
    buffer::{self, Image, Index},
    metric::{Metric, normalise_into},
    options::Options,
    pages::{self, ListBody, ListRecord},
    rabitq::{self, Code, EncodeScratch},
    rebuild::Rebuild,
    rotation::Rotation,
    rows::{Fit, Held, Sample},
    scan::ASSUMED_TOP_K,
    sorter::{Records, SampleRows, Values},
    source::{
        Batch, BatchRow, COUNT_BLOCKS, Count, HeldRows, Push,
        Sampler, Spill, draw_blocks, runs,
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
    if crate::pg::is_client_backend() {
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            message,
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    } else {
        report_warning(message, hint);
    }
}

/// Says that the system refused the memory a held table takes
/// (within the setting): the build reads the table again. The
/// index is the same, the build slower.
fn report_no_hold_memory() {
    report_fallback(
        "pg_cubelet: the system has no memory to hold the table's \
         rows: the build reads the table a second time"
            .to_string(),
        "nothing to do: the index is the same, only its build \
         slower. cubelet.build_work_mem is large enough to hold \
         the table, but the system had no memory free for it"
            .to_string(),
    );
}

/// Says that the count's random blocks held fewer live rows
/// (`seen`) than the k-means sample of the table's `live` rows
/// asks (`want`, for `n_lists` lists): it is of those rows. No
/// setting reads more blocks.
fn report_short_count(
    seen: usize,
    want: usize,
    live: usize,
    n_lists: u32,
) {
    let (seen_a_list, want_a_list) =
        rows_a_list(seen, want, live, n_lists);
    report_fallback(
        format!(
            "pg_cubelet: k-means trains on {seen} sample rows, not \
             {want}: the table's rows were counted from random \
             blocks, which hold no more live rows"
        ),
        format!(
            "nothing to do: the index is built, its lists placed \
             from about {seen_a_list} sample rows each, not \
             {want_a_list}, which can cost a scan some speed at \
             a given recall"
        ),
    );
}

/// Sample rows a list: `seen` and `want` over the lists a batch
/// trains ([`kmeans::batch_lists`]), not `n_lists`. `want` is the
/// sample the table's `live` rows ask; it rounds up, so a short
/// sample never reads as the full one.
fn rows_a_list(
    seen: usize,
    want: usize,
    live: usize,
    n_lists: u32,
) -> (usize, usize) {
    (
        seen / kmeans::batch_lists(seen, n_lists),
        want.div_ceil(kmeans::batch_lists(live, n_lists)),
    )
}

/// A WARNING with a hint.
fn report_warning(
    message: String,
    hint: String,
) {
    pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_WARNING,
        message,
        pgrx::function_name!(),
    )
    .set_hint(hint)
    .report(PgLogLevel::WARNING);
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

/// Most a build holds, in bytes: a `cubelet.build_work_mem` of
/// `kb`.
const fn build_memory(kb: i32) -> u64 {
    kb as u64 * 1024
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
    /// TEST-ONLY: hold the k-means sample as the column's own
    /// values, whatever its rows' spread.
    pub(crate) static TEST_OWN_SAMPLE: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the count reads this many random blocks, no more.
    pub(crate) static TEST_COUNT_BLOCKS: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the sorts' memory in bytes, in place of the share
    /// of `cubelet.build_work_mem`: a small one forces a sort to
    /// write its runs to disk.
    pub(crate) static TEST_SORT_MEMORY: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the bytes held rows may take, in place of half the
    /// memory: past them a held build streams.
    pub(crate) static TEST_HOLD_LIMIT: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the system refuses the memory for held rows.
    pub(crate) static TEST_NO_HOLD_MEMORY: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the count's first draw of random blocks, widened
    /// as any draw is.
    pub(crate) static TEST_FIRST_DRAW: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the most rows of a batch of the k-means sample,
    /// in place of what the memory holds: a small one trains a
    /// small table in several batches.
    pub(crate) static TEST_BATCH_ROWS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: a cancel arrives as the sample's batches past
    /// the first are read back.
    pub(crate) static TEST_CANCEL_BATCHES: Cell<bool> =
        const { Cell::new(false) };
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

fn test_no_hold_memory() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NO_HOLD_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

/// TEST-ONLY: raises this backend's cancel flags if
/// [`TEST_CANCEL_BATCHES`] is set: the next interrupt check takes
/// the cancel.
fn test_cancel_batches() {
    #[cfg(feature = "pg_test")]
    if TEST_CANCEL_BATCHES.with(Cell::get) {
        // SAFETY: this backend's own flags, as a cancel's signal
        // handler sets them.
        unsafe {
            pg_sys::QueryCancelPending = 1;
            pg_sys::InterruptPending = 1;
        }
    }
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

fn test_batch_rows() -> Option<usize> {
    #[cfg(feature = "pg_test")]
    return TEST_BATCH_ROWS.with(Cell::get);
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
/// fewer live rows than a batch of the k-means sample draws four
/// times the blocks, up to [`MAX_DRAW`]. The sample's later batches
/// widen no count: they are of the rows seen, however few (a
/// `STORAGE PLAIN` column's rows a block are), and the build says
/// so ([`report_short_count`]).
fn next_draw(
    n: u32,
    blocks: u32,
    (rows, live, live_seen): (u64, u64, u64),
    threshold: u32,
) -> Option<Option<u32>> {
    let looks_flat = rows < u64::from(threshold) || live == 0;
    let enough = live_seen >= live.min(MAX_BATCH_ROWS as u64);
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
    memory: u64,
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

    /// Scans the heap.
    fn scan(
        &self,
        range: ScanRange,
        each: &mut dyn FnMut(IndexRow<'_>, bool),
    ) {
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
            );
        }
    }

    fn read(
        &self,
        row: &IndexRow<'_>,
        alive: bool,
    ) -> Option<(BatchRow, Vec<f32>)> {
        read_row(row, alive, self.scan_filter())
    }

    /// Scans the heap's `chosen` blocks, run by run.
    fn scan_chosen(
        &self,
        chosen: &[u32],
        each: &mut dyn FnMut(IndexRow<'_>, bool),
    ) {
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
    /// The rows the sampler kept for calibration.
    found: Vec<(calibrate::Tid, Vec<f32>)>,
    /// Planned flat, or the counted rows were gone by the sample.
    is_flat: bool,
}

/// What the assign/encode pass left for the write.
struct Encoded {
    records: Records,
    values: Option<Values>,
    counts: Vec<u32>,
    nulls: u32,
    total: u64,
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
/// index_tuples)` for `IndexBuildResult`.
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
) -> (f64, f64) {
    // SAFETY: `ambuild` holds the new index open and locked.
    let idx = unsafe { Index::from_raw(index) };
    check_dimension(dim);
    // SAFETY: what `ambuild` was handed.
    let rebuild = unsafe { is_rebuild(idx, index_info) };
    // SAFETY: `ambuild` holds the table open.
    let (heap_id, owner) =
        unsafe { ((*heap).rd_id, (*(*heap).rd_rel).relowner) };
    let dim_n = dim as usize;
    let memory = build_memory(crate::gucs::BUILD_WORK_MEM.get());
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
        batch_rows: batch_rows(dim_n, memory),
        code_bytes: pages::code_bytes(dim_n),
        filter: filter.as_ref().map(|f| (f.kind, f.heap_attnum)),
    };
    let mut phases = Phases::start();

    let (counted, held) = count_rows(&ctx, &mut phases);
    let plan = plan_calibration(&ctx, &counted);
    let trained =
        train(&ctx, &counted, &plan, held.as_ref(), &mut phases);
    let queries =
        calibration_rows(plan.drawn.as_ref(), &trained.found);
    let calibrate_now = plan.calibrating
        && !trained.is_flat
        && queries.len() >= calibrate::MIN_SAMPLES;
    let fallback = pick_fallback(
        &ctx,
        &counted,
        &trained,
        calibrate_now,
        &queries,
    );

    let pass_queries: &[calibrate::Query] = if calibrate_now {
        &queries
    } else {
        &[]
    };
    let (encoded, pass) =
        encode(&ctx, &trained.km, held, pass_queries, &mut phases);
    let written =
        write_index(&ctx, encoded, &trained, fallback, &mut phases);
    let total = written.total;
    if calibrate_now {
        calibrate_written(
            &ctx,
            written,
            pass,
            &trained.km,
            &queries,
            &plan,
            &mut phases,
        );
    }
    phases.report();

    (total as f64, total as f64)
}

/// Raises for more dimensions than a centroid page holds. Checked
/// whatever the table's size, and before the heap scan: a table
/// that builds flat today becomes clustered at a later REINDEX,
/// which would fail then instead of now
/// (`pages::max_centroid_dimension`).
fn check_dimension(dim: u32) {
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
}

/// Whether this build is a rebuild. A concurrent one also notes
/// the copy it replaces (`maintain::note_concurrent_copy`).
///
/// REINDEX, VACUUM FULL, CLUSTER and TRUNCATE rebuild through
/// `reindex_index`, which marks the index; CREATE INDEX does not
/// (nor ALTER TABLE .. TYPE, nor TRUNCATE of a table created in
/// the same transaction). REINDEX CONCURRENTLY builds an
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
) -> bool {
    // SAFETY: the caller's.
    let concurrent = unsafe { (*index_info).ii_Concurrent };
    let rebuild = crate::pg::reindex_is_processing(idx.oid())
        || (concurrent
            && !crate::pg::reports_create_index_concurrently());
    if rebuild && concurrent {
        // The REINDEX trigger moves the copied index's schedule
        // to this copy (`maintain::carry`).
        crate::maintain::note_concurrent_copy(idx.oid());
    }

    rebuild
}

/// The `count` phase: rows with a vector and live rows, from every
/// block or from random ones; a table that fits half the memory is
/// read and held, returned for the later phases, and never read
/// again.
fn count_rows(
    ctx: &BuildCtx,
    phases: &mut Phases,
) -> (Counted, Option<HeldRows>) {
    // SAFETY: `ambuild` holds the table open and locked.
    let table_bytes = unsafe { crate::pg::table_bytes(ctx.heap) };
    // SAFETY: as above.
    let blocks = unsafe { crate::pg::heap_blocks(ctx.heap) };
    let hold =
        !never_hold() && holds(table_bytes, ctx.half, ctx.memory);
    let mut draw = test_count_blocks()
        .or(test_first_draw())
        .or(first_draw(hold, blocks));
    let (counted, held) = loop {
        let chosen = draw
            .filter(|&n| n < blocks)
            .map(|n| draw_blocks(blocks, n, ctx.seed));
        let mut count = Count::default();
        // Rows of some blocks are no table to build from.
        let mut held = (hold && chosen.is_none()).then(|| {
            let limit = test_hold_limit().unwrap_or(ctx.memory / 2);
            HeldRows::new(ctx.dim_n, ctx.batch_rows, limit)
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
                let (entry, vector) = ctx
                    .read(&row, alive)
                    .expect("a row with a vector");
                let pushed = if test_no_hold_memory() {
                    Push::NoMemory
                } else {
                    rows.push(entry, &vector)
                };
                match pushed {
                    Push::Held => {}
                    Push::OverLimit => held = None,
                    Push::NoMemory => {
                        report_no_hold_memory();
                        held = None;
                    }
                }
            }
        };
        match &chosen {
            None => {
                ctx.scan(ScanRange::InOrder { progress }, &mut each)
            }
            Some(chosen) => ctx.scan_chosen(chosen, &mut each),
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
                    ctx.opts.small_n_threshold,
                )
            }
            _ => None,
        };
        if let Some(more) = next {
            draw = more;
            continue;
        }
        break (
            Counted {
                count,
                chosen,
                rows,
                live,
            },
            held,
        );
    };
    phases.end("count");
    debug1!(
        "pg_cubelet: build count read {} of {blocks} blocks",
        counted.chosen.as_ref().map_or(blocks, |c| c.len() as u32)
    );
    match &held {
        Some(rows) => debug1!(
            "pg_cubelet: build holds the table's rows ({} bytes)",
            rows.bytes()
        ),
        None => debug1!("pg_cubelet: build streams the table's rows"),
    }

    let kind = if counted.chosen.is_none() {
        RowCount::Exact
    } else {
        RowCount::Estimate
    };
    check_rows(counted.rows, kind);

    (counted, held)
}

/// Plans flat or clustered, and whether to calibrate; [`train`] can
/// still find the index flat. Says when `calibration_queries` goes
/// unused. Draws its sample before k-means, so a table of queries
/// that cannot be used fails a CREATE INDEX early.
fn plan_calibration(
    ctx: &BuildCtx,
    counted: &Counted,
) -> Plan {
    let opts = ctx.opts;
    let (rows, live) = (counted.rows, counted.live);
    let is_flat = rows == 0
        || rows < u64::from(opts.small_n_threshold)
        || live == 0;
    if is_flat && opts.calibration_queries.is_some() && !ctx.rebuild {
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
    let (drawn, queries_source) = if !calibrating {
        if !is_flat
            && opts.calibration_queries.is_some()
            && !ctx.rebuild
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
            ctx.heap_id,
            ctx.owner,
            ctx.heap_attnum,
            ctx.dim,
            ctx.seed,
            calibrate::query_sample_size(live as usize),
            ctx.rebuild,
        );
        let source = draw.source();
        (draw.into_drawn(), source)
    };

    Plan {
        planned_flat: is_flat,
        calibrating,
        drawn,
        queries_source,
    }
}

/// Sample, then k-means. A flat index, planned so or because the
/// counted rows were gone by the sample, gets one zero centroid.
fn train(
    ctx: &BuildCtx,
    counted: &Counted,
    plan: &Plan,
    held: Option<&HeldRows>,
    phases: &mut Phases,
) -> Trained {
    let (km, found) = if plan.planned_flat {
        (None, Vec::new())
    } else {
        sample_and_train(ctx, counted, plan, held, phases)
    };
    let is_flat = km.is_none();
    let km = km.unwrap_or_else(|| KMeans {
        centroids: vec![vec![0.0; ctx.dim_n]],
    });

    Trained { km, found, is_flat }
}

/// The clustered half of [`train`]: `None` for the centroids if the
/// table lost every row.
fn sample_and_train(
    ctx: &BuildCtx,
    counted: &Counted,
    plan: &Plan,
    held: Option<&HeldRows>,
    phases: &mut Phases,
) -> (Option<KMeans>, Vec<(calibrate::Tid, Vec<f32>)>) {
    let dim_n = ctx.dim_n;
    let live = counted.live as usize;
    let n_lists = if ctx.opts.n_lists == 0 {
        kmeans::default_n_lists(counted.rows as usize)
    } else {
        ctx.opts.n_lists
    };
    let seen = counted.count.live_seen as usize;
    let planned = kmeans::full_sample(seen, n_lists);
    let full = planned.min(most_sample(ctx.memory));
    let fit = batch_fit(ctx, seen, n_lists, full);
    let (places, rng) = kmeans::draw_sample(seen, full, ctx.seed);
    let query_rows = if plan.calibrating && plan.drawn.is_none() {
        let n = calibrate::sample_size(live).min(seen);
        calibrate::sample_rows(seen, n, ctx.seed)
    } else {
        Vec::new()
    };
    let mut sampler = Sampler::new(places, query_rows, fit, dim_n);
    #[cfg(feature = "pg_test")]
    if TEST_OWN_SAMPLE.with(Cell::get) {
        sampler = sampler.unprobed();
    }
    let mut spilled: Option<SampleRows> = None;
    let (mut sample, found) = loop {
        let mut spill = |place: usize, one: &Sample| {
            let rows = spilled.get_or_insert_with(|| {
                SampleRows::new(
                    one.held(),
                    dim_n,
                    spill_memory(ctx.memory),
                )
            });
            // Below `ROWS_PER_LIST` rows for each of
            // `MAX_BATCH_ROWS` lists.
            let place =
                u32::try_from(place).expect("a sample row's place");
            rows.put(place, one);
        };
        fill_sampler(
            ctx,
            counted,
            held,
            &mut sampler,
            &mut spill,
            phases,
        );
        match sampler.finish(&mut spill) {
            Ok(filled) => break filled,
            // The table's first rows settled it, and are unlike
            // the rest. Once: own values are not rounded.
            Err(own) => {
                debug1!(
                    "pg_cubelet: E3M4 rounds the k-means sample \
                     away: it is read again"
                );
                spilled = None;
                sampler = *own;
            }
        }
    };
    if let Some(rows) = spilled.as_mut() {
        rows.finish();
    }
    let held_as = sample.held();
    if fit.rounds() {
        debug1!(
            "pg_cubelet: the k-means sample is held as {}",
            match held_as {
                Held::FP8E3M4 => "E3M4",
                Held::FP32 | Held::FP16 => "the column's own values",
            }
        );
    }
    phases.end("sample");
    // The batches past the first, each read in the first's place.
    let batch_rows = fit.rows(held_as).max(1);
    let in_batches = spilled.is_some();
    let mut next = |batch: &mut Sample| {
        let Some(rows) = spilled.as_mut() else {
            return false;
        };
        test_cancel_batches();
        check_for_interrupts();
        batch.resize(batch_rows);
        let mut n = 0;
        while n < batch_rows && rows.next_into(batch, n) {
            n += 1;
        }
        batch.resize(n);

        n > 0
    };
    // A first batch that lost its every row leaves the next first.
    if sample.rows() == 0 && !next(&mut sample) {
        // A concurrent build's table lost every row.
        let lost = if plan.drawn.is_some() {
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
                Rebuild::of(ctx.idx).reindex()
            ),
        );

        return (None, found);
    }
    // A draw the memory cuts short has its own NOTICE.
    let want = kmeans::full_sample(live, n_lists)
        .min(most_sample(ctx.memory));
    if seen < want {
        report_short_count(seen, want, live, n_lists);
    }
    let available = if in_batches {
        batch_memory(ctx.memory, full, false)
    } else {
        ctx.memory
    };
    let batch_bytes = kmeans::batch_bytes(
        seen,
        n_lists,
        dim_n,
        held_as.row_bytes(dim_n),
        batch_rows.min(full),
    );
    report_short_memory(
        ctx,
        (full, planned),
        (batch_bytes, available),
        in_batches,
    );
    let mut trained = sample.rows();
    let km = KMeans::train_batches(
        &mut sample,
        dim_n,
        n_lists,
        ctx.metric,
        rng,
        ctx.parallelism,
        kmeans::MAX_ITERATIONS,
        |batch| {
            phases.sample();
            let more = next(batch);
            if more {
                trained += batch.rows();
            }

            more
        },
    );
    if in_batches {
        debug1!(
            "pg_cubelet: k-means trained on {trained} rows in \
             batches of {batch_rows}"
        );
    }
    drop(sample);
    // Its temporary files go before the records' sort starts.
    drop(spilled);
    phases.end("kmeans");

    (Some(km), found)
}

/// Bytes a row of the k-means sample takes while it is drawn: its
/// place and its row number, both ways (`Sampler`).
const DRAW_BYTES: u64 = 3 * size_of::<usize>() as u64;

/// The most rows of the k-means sample that `memory` draws: those
/// whose draw takes a quarter of it, at least a batch.
fn most_sample(memory: u64) -> usize {
    usize::try_from(memory / 4 / DRAW_BYTES)
        .unwrap_or(usize::MAX)
        .max(MAX_BATCH_ROWS)
}

/// The memory of the sort that holds the k-means sample past its
/// first batch: an eighth of `memory`, at most [`BATCH_BYTES`].
fn spill_memory(memory: u64) -> u64 {
    (memory / 8).min(BATCH_BYTES)
}

/// What a sample of `full` rows leaves of `memory` for a batch:
/// all of it where one batch of the column's own values holds the
/// sample, else less the draw and the later batches' sort.
fn batch_memory(
    memory: u64,
    full: usize,
    one_batch: bool,
) -> u64 {
    if one_batch {
        return memory;
    }

    memory
        .saturating_sub(spill_memory(memory))
        .saturating_sub(full as u64 * DRAW_BYTES)
}

/// The least memory whose batch ([`batch_memory`]) is `batch`
/// bytes, beside the draw of `full` rows where the sample is
/// `in_batches`.
fn memory_for(
    batch: u64,
    full: usize,
    in_batches: bool,
) -> u64 {
    if !in_batches {
        return batch;
    }
    let rest = batch + full as u64 * DRAW_BYTES;

    (rest + BATCH_BYTES).min((rest * 8).div_ceil(7))
}

/// The SQL that builds again with `need` bytes of memory. No
/// session's SET reaches a build that is no `client`'s (the
/// `auto_maintain` worker's).
fn memory_hint(
    need: u64,
    client: bool,
    reindex: &str,
) -> String {
    let set = format!(
        "SET cubelet.build_work_mem = '{}MB'",
        need.div_ceil(1 << 20)
    );

    if client {
        format!("{set}; {reindex}")
    } else {
        // A session open since before may not have it yet.
        format!(
            "ALTER SYSTEM {set}; SELECT pg_reload_conf(); then, in \
             a new session: {reindex}"
        )
    }
}

/// Says where the memory is too little for the k-means sample:
/// it draws `full` rows of the `planned` ([`most_sample`]), or a
/// least batch ([`kmeans::MIN_ROWS_PER_LIST`]) of `batch` bytes
/// is over the `available`.
fn report_short_memory(
    ctx: &BuildCtx,
    (full, planned): (usize, usize),
    (batch, available): (u64, u64),
    in_batches: bool,
) {
    const MB: u64 = 1 << 20;
    let reindex = Rebuild::of(ctx.idx).reindex();
    let client = crate::pg::is_client_backend();
    let setting = ctx.memory / MB;
    let short_draw = full < planned;
    let short_batch = batch > available;
    // One setting for both: the draw of all `planned` rows, and
    // a batch beside it.
    let mut need = 0;
    if short_draw {
        need = 4 * planned as u64 * DRAW_BYTES;
    }
    if short_batch {
        need = need.max(memory_for(batch, planned, in_batches));
    }
    if short_draw {
        report_fallback(
            format!(
                "pg_cubelet: k-means trains on {full} sample rows, \
                 not {planned}: cubelet.build_work_mem ({setting} \
                 MB) draws no more"
            ),
            memory_hint(need, client, &reindex),
        );
    }
    if short_batch {
        report_fallback(
            format!(
                "pg_cubelet: the least batch of the k-means sample \
                 takes {} MB, {} MB more than \
                 cubelet.build_work_mem ({setting} MB) leaves it",
                batch.div_ceil(MB),
                (batch - available).div_ceil(MB)
            ),
            memory_hint(need, client, &reindex),
        );
    }
}

/// The rows of a batch of the k-means sample of `full` rows that
/// the build's memory holds ([`batch_memory`]).
fn batch_fit(
    ctx: &BuildCtx,
    seen: usize,
    n_lists: u32,
    full: usize,
) -> Fit {
    let of =
        |memory| Fit::of(ctx.half, seen, n_lists, ctx.dim_n, memory);
    let whole = of(ctx.memory);
    let mut fit =
        of(batch_memory(ctx.memory, full, full <= whole.own()));
    // One batch as E3M4 too, where that holds the sample.
    if whole.holds_as_e3m4(full) {
        fit = fit.with_e3m4_of(whole);
    }
    if let Some(rows) = test_batch_rows() {
        fit = fit.capped(rows);
    }

    fit
}

/// Offers the live rows to `sampler`, from the held table or a
/// second read of the counted blocks.
fn fill_sampler(
    ctx: &BuildCtx,
    counted: &Counted,
    held: Option<&HeldRows>,
    sampler: &mut Sampler,
    spill: Spill,
    phases: &Phases,
) {
    let keep = test_keep_rows().unwrap_or(usize::MAX);
    let mut offered = 0usize;
    if let Some(held) = held {
        for batch in held.batches() {
            for (row, v) in batch.rows().iter().zip(batch.vectors()) {
                if row.alive && offered < keep {
                    offered += 1;
                    sampler.offer(row.tid, || v.to_vec(), spill);
                }
            }
        }

        return;
    }
    let mut each = |row: IndexRow<'_>, alive: bool| {
        if offered >= keep || !alive || !row.has_vector() {
            return;
        }
        offered += 1;
        if offered.is_multiple_of(SCAN_SAMPLE_ROWS) {
            phases.sample();
        }
        let tid = pgrx::itemptr::item_pointer_get_both(row.tid());
        sampler.offer(
            tid,
            || ctx.read(&row, true).expect("a row with a vector").1,
            spill,
        );
    };

    match &counted.chosen {
        None => ctx
            .scan(ScanRange::InOrder { progress: false }, &mut each),
        Some(chosen) => ctx.scan_chosen(chosen, &mut each),
    }
}

/// The queries calibration runs: the drawn table's, else the rows
/// the sampler kept (each leaves itself out).
fn calibration_rows<'a>(
    drawn: Option<&'a Drawn>,
    found: &'a [(calibrate::Tid, Vec<f32>)],
) -> Vec<calibrate::Query<'a>> {
    match drawn {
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
    }
}

/// Says why a clustered index of enough rows goes uncalibrated, if
/// it does.
fn pick_fallback(
    ctx: &BuildCtx,
    counted: &Counted,
    trained: &Trained,
    calibrate_now: bool,
    queries: &[calibrate::Query],
) -> Fallback {
    let (rows, live) = (counted.rows, counted.live);
    if trained.is_flat
        || rows < calibrate::MIN_ROWS as u64
        || calibrate_now
    {
        return Fallback::None;
    }
    // SAFETY: plain backend state.
    let block = unsafe { pg_sys::IsTransactionBlock() };
    let hint = vacuum_hint(
        block,
        &ctx.idx.table_sql_name(),
        &Rebuild::of(ctx.idx).reindex(),
    );
    // `calibration_queries::draw` refuses fewer than `MIN_SAMPLES`:
    // only row queries fall short.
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
}

/// The `scan` phase: assigns and encodes every row, live rows into
/// the exact pass, every record into the sort.
fn encode<'q>(
    ctx: &BuildCtx,
    km: &KMeans,
    held: Option<HeldRows>,
    pass_queries: &'q [calibrate::Query<'q>],
    phases: &mut Phases,
) -> (Encoded, calibrate::ExactPass<'q>) {
    let (dim_n, code_bytes, has_filter) =
        (ctx.dim_n, ctx.code_bytes, ctx.has_filter());
    let (metric, parallelism) = (ctx.metric, ctx.parallelism);
    let n_lists = km.centroids.len();
    // Only a calibrating build is handed queries.
    let calibrating = !pass_queries.is_empty();
    let rotation = Rotation::new(ctx.seed, dim_n);
    let mut pass =
        calibrate::ExactPass::new(metric, pass_queries, parallelism);
    let held_bytes = held.as_ref().map_or(0, HeldRows::bytes);
    let (records_memory, values_memory) = sort_memory(
        ctx.memory,
        held_bytes,
        ctx.batch_rows,
        dim_n,
        n_lists,
        code_bytes,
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
            km,
            &rotation,
            metric,
            parallelism,
        );
        if calibrating {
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
            let batch_rows = ctx.batch_rows;
            let mut batch = Batch::with_capacity(dim_n, batch_rows);
            ctx.scan(ScanRange::Table, &mut |row, alive| {
                if let Some((entry, vector)) = ctx.read(&row, alive) {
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

    (
        Encoded {
            records,
            values,
            counts,
            nulls,
            total,
        },
        pass,
    )
}

/// Returns each list's head block (`INVALID_BLOCK` if it has no
/// page) and page count, laid out in list order from block
/// `first`. A flat index's one chain has a head even when empty.
fn layout_lists(
    counts: &[u32],
    code_bytes: usize,
    has_filter: bool,
    is_flat: bool,
    first: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut heads = vec![INVALID_BLOCK; counts.len()];
    let mut lengths = vec![0u32; counts.len()];
    let mut next_block = first;
    let min_pages = is_flat as usize;
    for (i, &count) in counts.iter().enumerate() {
        let page_count = pages::list_page_count(
            count as usize,
            code_bytes,
            has_filter,
        )
        .max(min_pages) as u32;
        if page_count > 0 {
            heads[i] = next_block;
            lengths[i] = page_count;
            next_block += page_count;
        }
    }

    (heads, lengths)
}

/// The `write` phase: the metapage (uncalibrated), the stats page,
/// the directory, then each list's pages in sort order.
fn write_index(
    ctx: &BuildCtx,
    encoded: Encoded,
    trained: &Trained,
    fallback: Fallback,
    phases: &mut Phases,
) -> Written {
    let Encoded {
        mut records,
        values,
        counts,
        nulls,
        total,
    } = encoded;
    let (idx, dim_n) = (ctx.idx, ctx.dim_n);
    let (code_bytes, has_filter) = (ctx.code_bytes, ctx.has_filter());
    let (km, is_flat) = (&trained.km, trained.is_flat);
    let n_lists = km.centroids.len();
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
    let (heads, lengths) = layout_lists(
        &counts,
        code_bytes,
        has_filter,
        is_flat,
        dir_start + d_pages as u32,
    );
    let (rotation_rounds, bq_bits, code_bits) =
        metapage::native_codec(ctx.dim);
    let opts = ctx.opts;
    let (filter_kind, filter_heap_attnum) = ctx.meta_filter();
    let meta = MetaPage {
        metric: ctx.metric,
        is_flat,
        heap_attnum: ctx.heap_attnum,
        dim: ctx.dim,
        n_lists: n_lists as u32,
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
        seed: ctx.seed,
        centroid_dir_start: dir_start,
        filter_kind,
        filter_heap_attnum,
        stats_start: if has_filter {
            1
        } else {
            INVALID_BLOCK
        },
        inserted_since_build: 0,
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
        &heads,
        &counts,
        d_pages,
        dir_start,
    );
    write_lists(
        idx,
        &mut records,
        &heads,
        &counts,
        code_bytes,
        has_filter,
        &lengths,
    );
    drop(records);
    phases.end("write");

    Written {
        meta,
        heads,
        pages: lengths,
        counts,
        total,
    }
}

/// Calibrate on the written lists, then write the metapage again.
fn calibrate_written(
    ctx: &BuildCtx,
    written: Written,
    pass: calibrate::ExactPass,
    km: &KMeans,
    queries: &[calibrate::Query],
    plan: &Plan,
    phases: &mut Phases,
) {
    let Written {
        mut meta,
        heads,
        pages,
        counts,
        ..
    } = written;
    let opts = ctx.opts;
    let started = std::time::Instant::now();
    let lists = WrittenLists {
        index: ctx.idx,
        heads: &heads,
        pages,
    };
    let built = calibrate::Built {
        metric: ctx.metric,
        seed: ctx.seed,
        kernel: super::scan::kernel_for_scan(),
        dim: ctx.dim_n,
        has_filter: ctx.has_filter(),
        centroids: &km.centroids,
        counts: &counts,
        pages: &lists,
    };
    let pinned_pool = (opts.rescore_multiplier > 0)
        .then(|| opts.rescore_multiplier * ASSUMED_TOP_K as u32);
    let settings = calibrate::Settings {
        target: opts.target_recall,
        pinned_pool,
        workers: ctx.parallelism,
    };
    let interrupt = || {
        check_for_interrupts();
        phases.sample();
    };
    let outcome = calibrate::calibrate(
        &built,
        &settings,
        queries,
        pass.finish(),
        &interrupt,
    );
    report_calibration(
        &outcome,
        opts,
        km.centroids.len(),
        plan.drawn.as_ref(),
        pinned_pool.is_some(),
        started.elapsed().as_secs_f64(),
    );
    meta.calib_nprobe = outcome.nprobe;
    meta.calib_pool = outcome.pool;
    meta.calib_samples = outcome.samples;
    meta.calib_reached = outcome.reached;
    meta.calib_recall = outcome.recall as f32;
    meta.calib_queries = plan.queries_source;
    metapage::rewrite(ctx.idx, &meta);
    phases.end("calibrate");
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

    let workers = parallelism.min(vectors.len());
    let chunk_len = vectors.len().div_ceil(workers);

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

    /// The rows a list are the sample over the lists a batch
    /// trains (at most 100,000, at most the rows seen); the want
    /// figure rounds up, so a sample a few rows short still shows
    /// the lesser figure.
    #[test]
    fn rows_a_list_are_of_the_lists_a_batch_trains() {
        // 200,000 lists asked: a batch trains 100,000.
        assert_eq!(
            rows_a_list(150_000, 1_000_000, 1_000_000, 200_000),
            (1, 10)
        );
        // 1,000 lists asked of 50 rows seen: 50 lists.
        assert_eq!(rows_a_list(50, 5_000, 5_000, 1_000), (1, 5));
        assert_eq!(
            rows_a_list(2_780_000, 2_796_202, 5_000_000, 20_000),
            (139, 140)
        );
        assert_eq!(
            rows_a_list(2_500_000, 5_000_000, 5_000_000, 20_000),
            (125, 250)
        );
    }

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
    /// fewer live rows than a batch of the sample, up to every
    /// block.
    #[test]
    fn a_count_widens_until_it_sees_a_batch() {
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
        // A table below a batch: every live row is enough.
        let few = (50_000, 30_000, 30_000);
        assert_eq!(next_draw(10, 1_000, few, 10_000), None);
    }

    /// A sample of one batch leaves a batch all the memory; a
    /// larger one less its sort's eighth, at most 64 MB, and 24
    /// bytes a row of the draw.
    #[test]
    fn a_batch_leaves_room_for_the_later_batches() {
        let (mb, gb) = (1u64 << 20, 1u64 << 30);
        assert_eq!(batch_memory(gb, 100_000, true), gb);
        assert_eq!(
            batch_memory(gb, 2_500_000, false),
            gb - 64 * mb - 60_000_000
        );
        assert_eq!(
            batch_memory(128 * mb, 250_000, false),
            112 * mb - 6_000_000
        );
        assert_eq!(batch_memory(mb, 1_000_000, false), 0);
    }

    /// The draw takes at most a quarter of the memory, so a batch
    /// keeps five eighths; a batch's rows are always drawn.
    #[test]
    fn the_draw_takes_a_quarter_of_the_memory() {
        let mb = 1u64 << 20;
        assert_eq!(most_sample(64 * mb), 699_050);
        assert_eq!(most_sample(256 * mb), 2_796_202);
        assert_eq!(most_sample(mb), MAX_BATCH_ROWS);
        for memory in [64 * mb, 256 * mb, 1 << 41] {
            let left =
                batch_memory(memory, most_sample(memory), false);
            assert!(left >= memory / 8 * 5);
        }
    }

    /// The memory a hint names leaves its batch the bytes asked.
    #[test]
    fn the_memory_hinted_holds_the_batch() {
        let mb = 1u64 << 20;
        assert_eq!(memory_for(100 * mb, 250_000, false), 100 * mb);
        for (batch, full) in
            [(10 * mb, 150_000), (800 * mb, 2_500_000)]
        {
            let need = memory_for(batch, full, true);
            assert!(batch_memory(need, full, false) >= batch);
            assert!(batch_memory(need - mb, full, false) < batch);
        }
        assert_eq!(
            memory_hint(100 * mb + 1, true, "REINDEX INDEX i"),
            "SET cubelet.build_work_mem = '101MB'; REINDEX INDEX i"
        );
        assert!(
            memory_hint(mb, false, "REINDEX INDEX i").starts_with(
                "ALTER SYSTEM SET cubelet.build_work_mem"
            )
        );
    }

    /// A build holds the setting's kB, up to the 2 TB an integer
    /// setting takes.
    #[test]
    fn a_build_holds_the_settings_kilobytes() {
        assert_eq!(build_memory(64 << 10), 64 << 20);
        let most = build_memory(crate::gucs::MAX_BUILD_WORK_MEM);
        assert_eq!(most, (1 << 41) - 1024);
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
