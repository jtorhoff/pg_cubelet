//! `ambuild`'s body. The block layout is computed before any page is
//! written, so each page is written once, in increasing block order:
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
//! The vectors are held in a [`Spool`] until the pages are written:
//! in memory, or in a temporary file once the rows pass what the
//! machine can spare ([`MemoryBudget`]). A NOTICE says when
//! `temp_file_limit` cannot hold the file, or what is left in memory
//! passes the budget too. Each phase's wall time is logged at
//! `DEBUG1` ([`Phases`]).

use std::borrow::Cow;
use std::thread;

use pgrx::prelude::*;

use super::{
    calibrate,
    kmeans::{self, KMeans},
    filter::FilterKind,
    metapage::{
        self, Fallback, INVALID_BLOCK, MetaPage, QueriesSource,
    },
    buffer::{self, Image, Index},
    metric::{Metric, normalise_into},
    options::{CheckedRow, Options, Precision},
    pages::{self, ListBody, ListRecord},
    rabitq::{self, Code, EncodeScratch},
    rebuild::Rebuild,
    rotation::Rotation,
    rows::Rows,
    scan::ASSUMED_TOP_K,
    spill::Spool,
    stats::FilterStats,
};
use crate::calibration_queries::{self, Drawn};

/// Rows per assign-and-encode batch.
const ASSIGN_BATCH_ROWS: usize = 65_536;

/// Wall time and `RssAnon` per build phase, logged at `DEBUG1` once
/// the build is done: at the phase's end and its peak, from samples
/// the phase takes as it goes ([`Phases::sample`]). `kmeans` includes
/// drawing the `calibration_queries` sample.
struct Phases {
    last: std::time::Instant,
    peak: std::cell::Cell<Option<u64>>,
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
            peak: std::cell::Cell::new(None),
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

/// A build holds every row until its pages are written. Past half
/// the memory it can use beyond `shared_buffers` (or
/// `maintenance_work_mem`, if larger) it risks being killed for
/// memory: it moves the vectors to a temporary file (or says so
/// once, if `temp_file_limit` cannot hold it), and if what is left
/// passes too, says so once. Each row counts what the build holds
/// for it by the end ([`held_bytes_per_row`], then
/// [`kept_bytes_per_row`]), and a spilled build its k-means sample
/// read back; calibration's copy of the codes, chunk slack and other
/// backends come on top. The other half is what covers them, so do
/// not raise the limit to all of it.
struct MemoryBudget {
    limit: Option<u64>,
    held: u64,
    noticed: bool,
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: replaces the budget's limit, to reach it at test
    /// sizes.
    pub(crate) static TEST_BUDGET_LIMIT:
        std::cell::Cell<Option<u64>> = const {
        std::cell::Cell::new(None)
    };
}

impl MemoryBudget {
    fn new() -> Self {
        let limit = budget_bytes(
            usable_memory_bytes(),
            crate::pg::shared_buffers_bytes(),
            crate::pg::maintenance_work_mem_bytes(),
        );
        #[cfg(feature = "pg_test")]
        let limit = TEST_BUDGET_LIMIT.get().or(limit);
        Self {
            limit,
            held: 0,
            noticed: false,
        }
    }

    fn release(
        &mut self,
        bytes: u64,
    ) {
        debug_assert!(bytes <= self.held);
        self.held = self.held.saturating_sub(bytes);
    }

    /// The next pass of the limit is reported again.
    fn rearm(&mut self) {
        self.noticed = false;
    }

    /// True the first time the bytes held pass the limit.
    fn hold(
        &mut self,
        bytes: u64,
    ) -> bool {
        self.held += bytes;
        match self.limit {
            Some(limit) if !self.noticed && self.held > limit => {
                self.noticed = true;
                true
            }
            _ => false,
        }
    }

    /// `when` ends the message, e.g. `at 101 rows`.
    fn notice_over(
        &self,
        when: &str,
        hint: &str,
    ) {
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "pg_cubelet: the build passed its memory budget of \
                 {:.2} GB {when} (half the memory \
                 available to Postgres beyond shared_buffers, or \
                 maintenance_work_mem if larger, but at most that \
                 memory)",
                self.limit.unwrap_or(0) as f64 / 1e9,
            ),
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    }
}

const OVER_BUDGET_HINT: &str = "a build that runs out of memory is \
     killed: build on a machine with more memory, or partition the \
     table";

const NO_SPILL_HINT: &str = "temp_file_limit is too small for the \
     build to move its vectors to a temporary file: raise it (SET \
     temp_file_limit = -1, superuser), or build on a machine with \
     more memory";

/// Ends a HINT where smaller vectors help, by the bytes a component
/// the build holds now.
fn smaller_rows(component_bytes: usize) -> &'static str {
    match component_bytes {
        1 => "",
        2 => {
            "; or hold 1 byte a component, not 2, with precision = \
             f8unit (unit vectors only), in CREATE INDEX .. WITH or \
             ALTER INDEX .. SET"
        }
        _ => {
            "; or hold 2 bytes a component, not 4, with precision = \
             f16, or 1 with f8unit (unit vectors only), in CREATE \
             INDEX .. WITH or ALTER INDEX .. SET"
        }
    }
}

/// Whether a file of every row's vector fits `temp_file_limit`: as
/// many rows as the planner estimates the table holds, in at most
/// `table_bytes`, never fewer than the scan has shown.
fn spill_fits(
    rows_seen: usize,
    estimated_rows: f64,
    table_bytes: u64,
    row_bytes: usize,
) -> bool {
    let row_bytes = row_bytes as u64;
    // Never analyzed, the planner takes a vector to be 32 bytes
    // wide and overcounts the rows of an inline one. The table's
    // bytes bound the file unless it compresses its vectors: then
    // the write's 53400 names the limit.
    let estimated = (estimated_rows.max(0.0) as u64)
        .saturating_mul(row_bytes)
        .min(table_bytes);
    let bytes = estimated.max(rows_seen as u64 * row_bytes);
    crate::pg::temp_file_limit_bytes()
        .is_none_or(|limit| bytes <= limit)
}

/// What the build holds for one row by the time its pages are
/// written: the vector, `component_bytes` a component (4, or 2 for a
/// `halfvec` column), then [`kept_bytes_per_row`].
pub(crate) fn held_bytes_per_row(
    dim: usize,
    component_bytes: usize,
) -> u64 {
    (dim * component_bytes) as u64 + kept_bytes_per_row(dim)
}

/// What the build holds for one row with the vectors spilled: its
/// [`CollectedRow`], its code and [`Assigned`] scalars, and its
/// place in a list.
pub(crate) fn kept_bytes_per_row(dim: usize) -> u64 {
    let assigned = pages::code_bytes(dim) + 4 * size_of::<f32>();
    (size_of::<CollectedRow>() + assigned + size_of::<u32>()) as u64
}

fn budget_bytes(
    usable: Option<u64>,
    shared_buffers: u64,
    maintenance_work_mem: u64,
) -> Option<u64> {
    // Never past what is left: a larger `maintenance_work_mem` must
    // not silence the notice where it matters most. Nothing left
    // (`shared_buffers` at or past the limit): no budget to compare,
    // rather than a notice on every row.
    let free = usable?.saturating_sub(shared_buffers);
    (free > 0).then(|| (free / 2).max(maintenance_work_mem).min(free))
}

/// Physical memory, or the cgroup limit if lower: in a container the
/// cgroup is what the OOM killer enforces, and the limit in force is
/// the smallest on the way to the root. `None` where neither can be
/// read (not Linux).
fn usable_memory_bytes() -> Option<u64> {
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| status_kb(&t, "MemTotal:"));
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|t| {
            cgroup_limit_files(&t)
                .iter()
                .filter_map(|f| std::fs::read_to_string(f).ok())
                .filter_map(|t| cgroup_limit(&t))
                .min()
        });
    match (total, cgroup) {
        (Some(t), Some(c)) => Some(t.min(c)),
        (t, c) => t.or(c),
    }
}

/// The memory limit files of this process's cgroup and its
/// ancestors: v2's `memory.max` (the `0::` line), v1's
/// `memory.limit_in_bytes` (the line naming the `memory`
/// controller). In a container the cgroup's own path is often not
/// mounted, but its root, the container's cgroup, is.
fn cgroup_limit_files(proc_self_cgroup: &str) -> Vec<String> {
    let mut files = Vec::new();
    for line in proc_self_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(_), Some(controllers), Some(path)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (root, file) = if controllers.is_empty() {
            ("", "memory.max")
        } else if controllers.split(',').any(|c| c == "memory") {
            ("/memory", "memory.limit_in_bytes")
        } else {
            continue;
        };
        files.extend(
            cgroup_and_ancestors(path).map(|dir| {
                format!("/sys/fs/cgroup{root}{dir}/{file}")
            }),
        );
    }
    files
}

fn cgroup_and_ancestors(path: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(path.trim_end_matches('/')), |dir| {
        (!dir.is_empty()).then(|| &dir[..dir.rfind('/').unwrap_or(0)])
    })
}

/// v2's `max` means no limit; v1 writes a huge number instead, which
/// physical memory then undercuts.
fn cgroup_limit(memory_max: &str) -> Option<u64> {
    memory_max.trim().parse().ok()
}

/// The optional filter key column (`CREATE INDEX ... USING cubelet
/// (embedding <opclass>, tenant_id)`), validated before the build.
pub(crate) struct FilterSpec {
    /// The filter column's HEAP attribute number.
    pub(crate) heap_attnum: i16,
    /// Never [`FilterKind::None`].
    pub(crate) kind: FilterKind,
}

/// One heap tuple as [`super::heap::build_scan`] collects it: TID
/// and, on a filtered index, the filter value (`0` + `fnull = true`
/// for SQL NULL). Its vector is the same row of the build's
/// [`Spool`].
struct CollectedRow {
    tid: pg_sys::ItemPointerData,
    fval: i64,
    fnull: bool,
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

/// A snapshot registered for the build's exact fetches, unregistered
/// on drop.
struct RegisteredSnapshot(pg_sys::Snapshot);

impl RegisteredSnapshot {
    fn latest() -> Self {
        // SAFETY: the build runs in a transaction; the snapshot is
        // registered with its resource owner until `drop`.
        RegisteredSnapshot(unsafe {
            pg_sys::RegisterSnapshot(pg_sys::GetLatestSnapshot())
        })
    }

    /// `heap` under this snapshot, for no longer than it.
    ///
    /// # Safety
    /// `heap` is the open, locked table `cubelet` index `index` is
    /// on, for as long as the borrow.
    unsafe fn heap(
        &self,
        heap: pg_sys::Relation,
        index: pg_sys::Oid,
    ) -> super::heap::Heap<'_> {
        // SAFETY: the caller's table; the snapshot is registered
        // for the borrow.
        unsafe { super::heap::Heap::from_raw(heap, index, self.0) }
    }
}

impl Drop for RegisteredSnapshot {
    fn drop(&mut self) {
        // Unwinding from an error: the abort releases it.
        if thread::panicking() {
            return;
        }
        // SAFETY: registered by `latest`, unregistered once.
        unsafe { pg_sys::UnregisterSnapshot(self.0) };
    }
}

/// A rounded copy's exact rows (`calibrate::ExactRows`): each row's
/// vector fetched from the table by its TID. A row no version of
/// which the snapshot sees is gone: dead (updated or deleted, not
/// yet vacuumed), which the build still indexes.
struct TableRows<'a> {
    fetch: super::heap::Fetch<'a>,
    rows: &'a [CollectedRow],
    attnum: i16,
    /// `out`'s length: `vector_into` refuses another dimension.
    dim: usize,
    index: Index<'a>,
    precision: Precision,
}

impl calibrate::ExactRows for TableRows<'_> {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn read(
        &mut self,
        row: u32,
        out: &mut Vec<f32>,
    ) -> bool {
        out.clear();
        out.resize(self.dim, 0.0);
        self.fetch.vector_into(
            self.rows[row as usize].tid,
            self.attnum,
            out,
        )
    }

    fn reading_all(
        &mut self,
        why: calibrate::ReadAll,
    ) {
        let (why, gain, precision) = match why {
            calibrate::ReadAll::Crowded { cap, round } => (
                format!(
                    "more than {cap} candidates in its {round} round"
                ),
                "a wider precision may read fewer rows",
                self.precision.wider().unwrap_or(Precision::F32),
            ),
            calibrate::ReadAll::Unbounded => (
                "a near-zero vector rounds to zero at this \
                 precision, so under cosine the copy bounds no \
                 distance"
                    .to_string(),
                "to read fewer rows",
                Precision::F32,
            ),
        };
        report_fallback(
            format!(
                "pg_cubelet: calibration reads all {} rows by TID, \
                 which is slower but finds the same neighbours: \
                 {why}",
                self.rows.len()
            ),
            format!(
                "nothing to do; {gain}: {}",
                Rebuild::of(self.index).at_precision(precision)
            ),
        );
    }
}

/// Says that a rounded build's calibration fell back: a NOTICE to a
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
    // SAFETY: `ambuild` holds the table open and locked.
    let estimated_rows = unsafe { crate::pg::estimated_rows(heap) };
    // SAFETY: as above.
    let table_bytes = unsafe { crate::pg::table_bytes(heap) };

    // A NULL vector is skipped: nothing to score it against. A NULL
    // filter value is indexed (unfiltered scans return the row) and
    // never matches (`fnull`).
    let filter_kind = filter.as_ref().map(|f| f.kind);
    let mut phases = Phases::start();
    let mut collected = Vec::new();
    let mut vectors = Spool::new(dim as usize, opts.precision, half);
    let mut budget = MemoryBudget::new();
    let mut row_bytes =
        held_bytes_per_row(dim as usize, vectors.component_bytes());
    // SAFETY: what `ambuild` was handed.
    unsafe {
        super::heap::build_scan(
            heap,
            index,
            index_info,
            filter_kind,
            half,
            |row, alive| {
                let Some(mut vector) = row.vector() else {
                    return;
                };
                reject_non_finite(&vector, row.tid());
                // A dead row is clipped, not refused: no scan returns
                // it, and an older snapshot can keep it here after
                // the UPDATE the refusal's HINT asks for.
                if !alive {
                    opts.precision.clip(&mut vector);
                } else {
                    opts.precision.check_row(
                        &vector,
                        CheckedRow::Stored(
                            pgrx::itemptr::item_pointer_get_both(
                                row.tid(),
                            ),
                        ),
                        idx,
                        None,
                    );
                }
                let (fval, fnull) = match row.filter_value() {
                    Some(value) => (value, false),
                    None => (0, filter_kind.is_some()),
                };
                let over = budget.hold(row_bytes);
                if collected.len().is_multiple_of(SCAN_SAMPLE_ROWS) {
                    phases.sample();
                }
                vectors.push(&vector);
                collected.push(CollectedRow {
                    tid: row.tid(),
                    fval,
                    fnull,
                });
                let at = || format!("at {} rows", collected.len());
                if over && vectors.is_spilled() {
                    budget.notice_over(&at(), OVER_BUDGET_HINT);
                } else if over
                    && !spill_fits(
                        collected.len(),
                        estimated_rows,
                        table_bytes,
                        dim as usize * vectors.component_bytes(),
                    )
                {
                    let hint = format!(
                        "{NO_SPILL_HINT}{}",
                        smaller_rows(vectors.component_bytes())
                    );
                    budget.notice_over(&at(), &hint);
                } else if over {
                    vectors.spill();
                    let kept = kept_bytes_per_row(dim as usize);
                    budget.release(
                        (row_bytes - kept) * collected.len() as u64,
                    );
                    // What is left may pass it too.
                    budget.rearm();
                    row_bytes = kept;
                    debug1!(
                        "pg_cubelet: the build's rows passed its \
                         memory budget at {} rows: moving their \
                         vectors to a temporary file",
                        collected.len()
                    );
                }
            },
        );
    }
    vectors.flush();
    phases.end("scan");

    let total = collected.len();
    if u32::try_from(total).is_err() {
        crate::errors::limit(format!(
            "pg_cubelet: a native index holds at most {} rows, the \
             table has {total}",
            u32::MAX
        ))
        .hint("partition the table")
        .raise();
    }
    let is_flat =
        total == 0 || total < opts.small_n_threshold as usize;
    let (filter_kind, filter_heap_attnum) = match &filter {
        Some(f) => (f.kind, f.heap_attnum),
        None => (FilterKind::None, 0),
    };

    if is_flat && opts.calibration_queries.is_some() && !rebuild {
        notice!(
            "pg_cubelet: calibration_queries is not used: the index \
             is flat ({total} rows, fewer than small_n_threshold = \
             {})",
            opts.small_n_threshold
        );
    }
    let seed = if opts.seed == 0 {
        derive_seed(idx.oid())
    } else {
        opts.seed as u64
    };
    // Before k-means, so a table of queries that cannot be used fails
    // a CREATE INDEX early.
    let (drawn, queries_source) = if is_flat {
        (None, QueriesSource::Rows)
    } else if total < calibrate::MIN_ROWS {
        if opts.calibration_queries.is_some() && !rebuild {
            notice!(
                "pg_cubelet: calibration_queries is not used: \
                 calibrating needs at least {} rows, the table has \
                 {total}",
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
            calibrate::query_sample_size(total),
            rebuild,
        );
        let source = draw.source();
        (draw.into_drawn(), source)
    };
    // Worker threads for k-means and the assign/encode pass
    // (`options::build_parallelism`).
    let parallelism = crate::engine::options::build_parallelism();

    let km = if is_flat {
        KMeans {
            centroids: vec![vec![0.0; dim as usize]],
        }
    } else {
        train_centroids(
            &vectors,
            &mut budget,
            total,
            seed,
            opts,
            metric,
            parallelism,
        )
    };
    let n_lists = km.centroids.len();
    if !is_flat {
        phases.end("kmeans");
    }

    let rotation = Rotation::new(seed, dim as usize);
    let code_bytes = pages::code_bytes(dim as usize);
    let has_filter = filter.is_some();

    // Assign and encode every row in parallel: each row's result
    // depends only on its vector and the fixed centroids and
    // rotation, so order does not matter. Which offset a row takes in
    // its list does, for identical bytes, so the per-list row lists
    // are filled by one sequential pass in `collected` order.
    let mut assigned = Assigned::with_capacity(total, code_bytes);
    vectors.for_each_batch(ASSIGN_BATCH_ROWS, &mut |batch| {
        assigned.append(assign_rows_parallel(
            batch,
            &km,
            &rotation,
            metric,
            parallelism,
        ));
        // On the caller's thread: the workers have joined.
        check_for_interrupts();
        phases.sample();
    });
    let mut lists: Vec<Vec<u32>> =
        (0..n_lists).map(|_| Vec::new()).collect();
    for (row, &cluster) in assigned.cluster.iter().enumerate() {
        lists[cluster as usize].push(row as u32);
    }
    let list_counts: Vec<usize> =
        lists.iter().map(Vec::len).collect();
    phases.end("assign");

    // The stats page sits at block 1, shifting the directory and
    // every list head by `stats_pages`.
    let stats_pages = has_filter as usize;
    let dir_start = 1 + stats_pages as u32;
    let d_pages = pages::dir_page_count(n_lists, dim as usize);
    let mut list_heads = vec![INVALID_BLOCK; n_lists];
    let mut next_block: u32 = dir_start + d_pages as u32;
    // A flat index's one chain has a head even when empty.
    let min_pages = is_flat as usize;
    for (i, &count) in list_counts.iter().enumerate() {
        let pc =
            pages::list_page_count(count, code_bytes, has_filter)
                .max(min_pages);
        if pc > 0 {
            list_heads[i] = next_block;
            next_block += pc as u32;
        }
    }

    let calibration = if is_flat {
        Err(calibrate::Skipped::Small)
    } else {
        // A rounded copy's truth is ranked on the table's rows,
        // fetched by TID under the latest snapshot.
        let rounding = vectors.rounding();
        let snapshot = rounding.map(|_| RegisteredSnapshot::latest());
        let mut table_rows = snapshot.as_ref().map(|snapshot| {
            // Under SERIALIZABLE each fetch would take a predicate
            // lock on its row, up to every row: one on the table
            // covers them all (the build reads it whole anyway).
            // Below SERIALIZABLE it is a no-op.
            // SAFETY: `ambuild` holds the table open and locked; the
            // snapshot is registered.
            unsafe {
                pg_sys::PredicateLockRelation(heap, snapshot.0)
            };
            // SAFETY: as above.
            let table = unsafe { snapshot.heap(heap, idx.oid()) };
            TableRows {
                fetch: table.fetch(),
                rows: &collected,
                attnum: heap_attnum,
                dim: dim as usize,
                index: idx,
                precision: opts.precision,
            }
        });
        let exact = table_rows.as_mut().zip(rounding).map(
            |(rows, rounding)| calibrate::Exact { rows, rounding },
        );
        calibrate_defaults(
            opts,
            metric,
            seed,
            &vectors,
            &km,
            &lists,
            &assigned,
            parallelism,
            drawn.as_ref(),
            &phases,
            exact,
            idx,
        )
    };
    let (
        calib_nprobe,
        calib_pool,
        calib_samples,
        calib_reached,
        calib_recall,
        calib_queries,
        calib_fallback,
    ) = match &calibration {
        Ok(c) => (
            c.nprobe,
            c.pool,
            c.samples,
            c.reached,
            c.recall as f32,
            queries_source,
            if c.diagnostics.gone > 0 {
                Fallback::DeadRows
            } else {
                Fallback::None
            },
        ),
        Err(skipped) => {
            let fallback = match skipped {
                calibrate::Skipped::Small => Fallback::None,
                calibrate::Skipped::Dead { .. } => {
                    Fallback::TooFewLive
                }
            };
            (0, 0, 0, false, 0.0, QueriesSource::Rows, fallback)
        }
    };
    if !is_flat {
        phases.end("calibrate");
    }

    metapage::write(
        idx,
        &MetaPage {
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
            calib_nprobe,
            calib_pool,
            calib_samples,
            calib_reached,
            calib_recall,
            calib_queries,
            calib_fallback,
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
        },
    );

    if has_filter {
        let stats = FilterStats::compute(
            collected.iter().map(|r| (r.fval, r.fnull)),
        );
        write_page(idx, &stats.page_body());
    }

    write_dir_pages(
        idx,
        dim as usize,
        &km.centroids,
        &list_heads,
        &list_counts,
        d_pages,
        dir_start,
    );

    let source = ListSource {
        collected: &collected,
        assigned: &assigned,
        code_bytes,
        has_filter,
    };
    for (i, rows) in lists.iter().enumerate() {
        if list_heads[i] == INVALID_BLOCK {
            continue;
        }
        write_list_pages(
            idx,
            &source,
            list_heads[i],
            rows,
            min_pages,
        );
    }
    phases.end("write");
    phases.report();

    (total as f64, total as f64)
}

/// A clustered index's centroids: k-means on a sample of the rows.
fn train_centroids(
    vectors: &Spool,
    budget: &mut MemoryBudget,
    total: usize,
    seed: u64,
    opts: &Options,
    metric: Metric,
    parallelism: usize,
) -> KMeans {
    let n_lists_requested = if opts.n_lists == 0 {
        kmeans::default_n_lists(total)
    } else {
        opts.n_lists
    };
    let dim = vectors.dim();
    let (sample, rng) = kmeans::draw_sample(total, seed);
    // Copied out of halves or the file: the sample counts again.
    if vectors.copies_rows()
        && budget.hold(
            (sample.len() * dim * vectors.component_bytes()) as u64,
        )
    {
        budget.notice_over(
            &format!(
                "copying its k-means sample of {} of its \
                 {total} rows",
                sample.len()
            ),
            &format!(
                "{OVER_BUDGET_HINT}{}",
                smaller_rows(vectors.component_bytes())
            ),
        );
    }
    let sample = vectors.sample_of(&sample);
    KMeans::train_sample(
        &sample,
        dim,
        n_lists_requested,
        metric,
        rng,
        parallelism,
    )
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

/// The sample the defaults are calibrated on (the `drawn` queries,
/// else table rows), and what it found: `Err` below
/// `calibrate::MIN_ROWS`, or for a rounded copy with too few sample
/// rows left in the table. Says what it chose in a NOTICE, and a
/// fallback by [`report_fallback`].
// one arg per build-resolved input
#[allow(clippy::too_many_arguments)]
fn calibrate_defaults(
    opts: &Options,
    metric: Metric,
    seed: u64,
    vectors: &dyn Rows,
    km: &KMeans,
    lists: &[Vec<u32>],
    assigned: &Assigned,
    parallelism: usize,
    drawn: Option<&Drawn>,
    phases: &Phases,
    exact: Option<calibrate::Exact<'_>>,
    index: Index,
) -> Result<calibrate::Outcome, calibrate::Skipped> {
    let started = std::time::Instant::now();
    let built = calibrate::Built {
        metric,
        seed,
        kernel: super::scan::kernel_for_scan(),
        dim: vectors.dim(),
        centroids: &km.centroids,
        lists,
        codes: &assigned.codes,
        rnorm: &assigned.rnorm,
        dot: &assigned.dot,
        rc: &assigned.rc,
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
    let outcome = match drawn {
        Some(drawn) => {
            let queries: Vec<&[f32]> =
                drawn.vectors().iter().map(Vec::as_slice).collect();
            calibrate::calibrate_on(
                &built, vectors, &settings, &queries, &interrupt,
                exact,
            )
        }
        None => calibrate::calibrate(
            &built, vectors, &settings, &interrupt, exact,
        ),
    };
    let vacuum = || {
        // SAFETY: plain backend state.
        let block = unsafe { pg_sys::IsTransactionBlock() };
        vacuum_hint(
            block,
            &index.table_sql_name(),
            &Rebuild::of(index).reindex(),
        )
    };
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(skipped @ calibrate::Skipped::Dead { live, tried }) => {
            report_fallback(
                format!(
                    "pg_cubelet: not calibrated: {live} of {tried} \
                     sampled rows are live, {} needed; the rest are \
                     dead (updated or deleted, not yet vacuumed), \
                     and the index takes the uncalibrated defaults",
                    calibrate::MIN_SAMPLES
                ),
                vacuum(),
            );
            return Err(skipped);
        }
        Err(skipped @ calibrate::Skipped::Small) => {
            return Err(skipped);
        }
    };
    let found = outcome.diagnostics;
    if found.gone > 0 {
        let short = if outcome.samples < found.wanted {
            format!(
                "; only {} of the {} sample rows wanted were live",
                outcome.samples, found.wanted
            )
        } else {
            String::new()
        };
        report_fallback(
            format!(
                "pg_cubelet: calibration met {} dead rows \
                 (updated or deleted, not yet vacuumed) among the \
                 rows it read and left them out; scans still read \
                 every dead row's entry until VACUUM, so recall may \
                 be below the calibrated figure{short}",
                found.gone
            ),
            vacuum(),
        );
    }
    let seconds = started.elapsed().as_secs_f64();
    let (target, n_lists) = (opts.target_recall, km.centroids.len());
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
        let hint = if pinned_pool.is_some() {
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
    Ok(outcome)
}

/// Every collected row's final-centroid assignment and RaBitQ code,
/// in `collected`'s order.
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
/// The result keeps `collected`'s order for the caller's positional
/// zip; the caller's sequential pass decides page offsets.
fn assign_rows_parallel(
    collected: &[&[f32]],
    km: &KMeans,
    rotation: &Rotation,
    metric: Metric,
    parallelism: usize,
) -> Assigned {
    if parallelism <= 1 || collected.is_empty() {
        return assign_chunk(collected, km, rotation, metric);
    }

    let workers = parallelism.min(collected.len()).max(1);
    let chunk_len = collected.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = collected
            .chunks(chunk_len)
            .map(|chunk| {
                scope.spawn(move || {
                    assign_chunk(chunk, km, rotation, metric)
                })
            })
            .collect();
        // Ascending chunk order: `collected`'s row order.
        let mut all = Assigned::with_capacity(
            collected.len(),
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

/// What the page writer reads a list's records from.
struct ListSource<'a> {
    collected: &'a [CollectedRow],
    assigned: &'a Assigned,
    code_bytes: usize,
    has_filter: bool,
}

impl ListSource<'_> {
    fn record(
        &self,
        row: usize,
    ) -> ListRecord<'_> {
        let a = self.assigned;
        let r = &self.collected[row];
        ListRecord {
            code: Cow::Borrowed(
                &a.codes[row * self.code_bytes
                    ..(row + 1) * self.code_bytes],
            ),
            rnorm: a.rnorm[row],
            dot: a.dot[row],
            rc: a.rc[row],
            tid: pgrx::itemptr::item_pointer_get_both(r.tid),
            fval: r.fval,
            fnull: r.fnull,
        }
    }
}

/// Writes the `d_pages`-page centroid directory (blocks
/// `dir_start..dir_start + d_pages`).
fn write_dir_pages(
    index: Index,
    dim: usize,
    centroids: &[Vec<f32>],
    list_heads: &[u32],
    list_counts: &[usize],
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
            body.extend_from_slice(
                &(list_counts[i] as u32).to_le_bytes(),
            );
        }

        write_page(index, &body);
    }
}

/// Writes one list's page chain (`rows` index into `source`, in build
/// order; layout in [`pages`]), at least `min_pages` pages.
fn write_list_pages(
    index: Index,
    source: &ListSource<'_>,
    head_block: pg_sys::BlockNumber,
    rows: &[u32],
    min_pages: usize,
) {
    let capacity = pages::list_entries_per_page(
        source.code_bytes,
        source.has_filter,
    );
    let n_pages = pages::list_page_count(
        rows.len(),
        source.code_bytes,
        source.has_filter,
    )
    .max(min_pages);

    for page_idx in 0..n_pages {
        let start = page_idx * capacity;
        let end = (start + capacity).min(rows.len());
        // The list's pages are sequential from `head_block` (module
        // docs), so the next block is arithmetic.
        let next = if page_idx + 1 < n_pages {
            head_block + page_idx as u32 + 1
        } else {
            INVALID_BLOCK
        };

        let mut body = ListBody::with_capacity(
            source.has_filter,
            source.code_bytes,
            end - start,
        );
        for &row in &rows[start..end] {
            body.push(&source.record(row as usize));
        }
        write_page(index, &body.finish(next));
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

    /// Only a precision smaller than the one held is suggested.
    #[test]
    fn smaller_rows_names_only_smaller_precisions() {
        let names = |bytes| {
            let hint = smaller_rows(bytes);
            (hint.contains("f16"), hint.contains("f8unit"))
        };
        assert_eq!(names(4), (true, true));
        assert_eq!(names(2), (false, true));
        assert_eq!(names(1), (false, false));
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
    fn budget_is_half_of_memory_beyond_shared_buffers_or_mwm_capped()
    {
        const GB: u64 = 1 << 30;
        // Half of what shared_buffers leaves.
        assert_eq!(
            budget_bytes(Some(128 * GB), 0, 64 << 20),
            Some(64 * GB)
        );
        assert_eq!(
            budget_bytes(Some(32 * GB), 8 * GB, 64 << 20),
            Some(12 * GB)
        );
        // maintenance_work_mem if larger, never past what is left.
        assert_eq!(
            budget_bytes(Some(8 * GB), 0, 6 * GB),
            Some(6 * GB)
        );
        assert_eq!(
            budget_bytes(Some(16 * GB), 0, 32 * GB),
            Some(16 * GB)
        );
        assert_eq!(
            budget_bytes(Some(16 * GB), 4 * GB, 32 * GB),
            Some(12 * GB)
        );
        // shared_buffers takes it all: no budget.
        assert_eq!(budget_bytes(Some(GB), 2 * GB, 0), None);
        assert_eq!(budget_bytes(Some(GB), GB, 64 << 20), None);
        assert_eq!(budget_bytes(None, 0, 16 * GB), None);
    }

    #[test]
    fn a_row_holds_its_vector_record_code_and_assignment() {
        let dim = 768;
        let held = held_bytes_per_row(dim, 4) as usize;
        let floats = dim * 4;
        let code = pages::code_bytes(dim);
        assert_eq!(
            held,
            floats + size_of::<CollectedRow>() + code + 16 + 4
        );
        // The figures docs/reference.md quotes.
        assert_eq!(held, 3_204);
        assert_eq!(held - floats, kept_bytes_per_row(dim) as usize);
        assert_eq!(kept_bytes_per_row(dim), 132);
        // A halfvec(768) column's.
        assert_eq!(held_bytes_per_row(dim, 2), 1_668);
    }

    #[test]
    fn a_phase_line_splits_into_its_phases_with_rss_present() {
        let phases = Phases {
            last: std::time::Instant::now(),
            peak: std::cell::Cell::new(None),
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
    fn hold_reports_crossing_the_limit_once() {
        let mut b = MemoryBudget {
            limit: Some(100),
            held: 0,
            noticed: false,
        };
        assert!(!b.hold(60));
        assert!(!b.hold(40));
        assert!(b.hold(1));
        assert!(!b.hold(1_000));
        let mut unknown = MemoryBudget {
            limit: None,
            held: 0,
            noticed: false,
        };
        assert!(!unknown.hold(u64::MAX / 2));
    }

    #[test]
    fn reads_memtotal_and_the_cgroup_v2_limit() {
        let meminfo = concat!(
            "MemTotal:       131072000 kB\n",
            "MemFree:         1000 kB\n",
        );
        assert_eq!(
            status_kb(meminfo, "MemTotal:"),
            Some(131_072_000 * 1024)
        );
        assert_eq!(status_kb("MemFree: 1 kB\n", "MemTotal:"), None);

        assert_eq!(
            cgroup_limit_files("0::/system.slice/pg.service\n"),
            [
                "/sys/fs/cgroup/system.slice/pg.service/memory.max",
                "/sys/fs/cgroup/system.slice/memory.max",
                "/sys/fs/cgroup/memory.max",
            ]
        );
        // cgroup v1 (and hybrid): the memory controller's line.
        let v1 = concat!(
            "12:cpu,cpuacct:/docker/abc\n",
            "4:memory:/docker/abc\n",
            "0::/docker/abc\n",
        );
        let files = cgroup_limit_files(v1);
        let root = "/sys/fs/cgroup/memory";
        assert!(
            files.contains(&format!(
                "{root}/docker/abc/memory.limit_in_bytes"
            )),
            "{files:?}"
        );
        assert!(
            files.contains(&format!("{root}/memory.limit_in_bytes")),
            "{files:?}"
        );
        assert!(
            !files.iter().any(|f| f.contains("cpu")),
            "{files:?}"
        );
        assert!(cgroup_limit_files("bogus\n").is_empty());
        assert_eq!(
            cgroup_limit("9223372036854771712\n"),
            Some(9_223_372_036_854_771_712)
        );

        assert_eq!(cgroup_limit("2147483648\n"), Some(2_147_483_648));
        assert_eq!(
            cgroup_and_ancestors("/system.slice/postgresql.service")
                .collect::<Vec<_>>(),
            ["/system.slice/postgresql.service", "/system.slice", ""]
        );
        assert_eq!(
            cgroup_and_ancestors("/").collect::<Vec<_>>(),
            [""]
        );
        assert_eq!(cgroup_limit("max\n"), None);
    }
}
