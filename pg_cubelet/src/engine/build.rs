//! `ambuild`'s body. The block layout is computed before any page is
//! written, so each page is written once, in increasing block order:
//! - block 0: the metapage ([`metapage::write`]);
//! - block 1, filtered clustered builds only: the filter-stats page
//!   ([`super::stats`]);
//! - the centroid directory ([`pages::dir_page_count`]);
//! - each list's page chain, lists in order, empty lists none.
//!
//! `Index::extend_unshared` hands out sequential blocks to the new
//! relation under `CREATE INDEX`'s exclusive lock, so the directory's
//! list heads are known arithmetically before any list page exists.
//!
//! Each row is encoded (`rabitq::encode_into`) against its centroid;
//! a cosine index encodes `x / |x|`. Codes depend only on `(seed,
//! row, centroid)`, so any `build_parallelism` writes the same bytes.
//! Each page is its own GenericXLog record.
//!
//! The vectors are held in [`ChunkedRows`] until the pages are
//! written; [`MemoryBudget`] says once when they pass what the
//! machine can spare. Each phase's wall time is logged at `DEBUG1`
//! ([`Phases`]).

use std::borrow::Cow;
use std::thread;

use pgrx::prelude::*;

use super::{
    calibrate,
    kmeans::{self, KMeans},
    filter::FilterKind,
    metapage::{self, INVALID_BLOCK, MetaPage, QueriesSource},
    buffer::{self, Image, Index},
    metric::{Metric, normalise_into},
    options::Options,
    pages::{self, ListBody, ListRecord},
    rabitq::{self, Code, EncodeScratch},
    rotation::Rotation,
    rows::{ChunkedRows, Rows},
    scan::ASSUMED_TOP_K,
    stats::FilterStats,
};
use crate::calibration_queries::{self, Drawn};

/// Rows per assign-and-encode batch.
const ASSIGN_BATCH_ROWS: usize = 65_536;

/// Wall time and `RssAnon` per build phase, logged at `DEBUG1` once
/// the build is done. `kmeans` includes drawing the
/// `calibration_queries` sample.
struct Phases {
    last: std::time::Instant,
    done: Vec<(&'static str, f64, Option<u64>)>,
}

impl Phases {
    fn start() -> Self {
        Self {
            last: std::time::Instant::now(),
            done: Vec::new(),
        }
    }

    fn end(
        &mut self,
        name: &'static str,
    ) {
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        self.done.push((name, seconds, rss_anon_bytes()));
        self.last = now;
    }

    fn report(&self) {
        let mut line = String::new();
        for (i, (name, seconds, rss)) in self.done.iter().enumerate()
        {
            if i > 0 {
                line.push_str(", ");
            }
            line.push_str(&format!("{name} {seconds:.2} s"));
            if let Some(bytes) = rss {
                let label = if i == 0 {
                    "RssAnon "
                } else {
                    ""
                };
                line.push_str(&format!(
                    " ({label}{:.2} GB)",
                    *bytes as f64 / 1e9
                ));
            }
        }
        debug1!("pg_cubelet: build phases: {line}");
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

/// A build holds every vector until its pages are written. Past half
/// the memory it can use (or `maintenance_work_mem`, if larger) it
/// risks being killed for memory, so it says so once. It counts the
/// floats only: each row's TID and filter value, chunk slack, and
/// later its code and assignment come on top, a fair share at low
/// dimensions. The other half of memory is what covers them, so do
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

    fn notice_over(
        &self,
        rows: usize,
    ) {
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "pg_cubelet: the build's vectors passed its memory \
                 budget of {:.2} GB at {rows} rows (half the memory \
                 available to Postgres, or maintenance_work_mem if \
                 larger)",
                self.limit.unwrap_or(0) as f64 / 1e9,
            ),
            pgrx::function_name!(),
        )
        .set_hint(
            "a build that runs out of memory is killed: build on a \
             machine with more memory, or partition the table",
        )
        .report(PgLogLevel::NOTICE);
    }
}

fn budget_bytes(
    usable: Option<u64>,
    maintenance_work_mem: u64,
) -> Option<u64> {
    // Never past `usable`: a larger `maintenance_work_mem` must not
    // silence the notice where it matters most.
    usable
        .map(|bytes| (bytes / 2).max(maintenance_work_mem).min(bytes))
}

/// Physical memory, or the cgroup v2 limit if lower: in a container
/// the cgroup is what the OOM killer enforces, and the limit in force
/// is the smallest `memory.max` on the way to the root. `None` where
/// neither can be read (not Linux).
fn usable_memory_bytes() -> Option<u64> {
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| status_kb(&t, "MemTotal:"));
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|t| cgroup_v2_path(&t).map(str::to_owned))
        .and_then(|path| {
            cgroup_and_ancestors(&path)
                .filter_map(|dir| {
                    std::fs::read_to_string(format!(
                        "/sys/fs/cgroup{dir}/memory.max"
                    ))
                    .ok()
                })
                .filter_map(|t| cgroup_limit(&t))
                .min()
        });
    match (total, cgroup) {
        (Some(t), Some(c)) => Some(t.min(c)),
        (t, c) => t.or(c),
    }
}

fn cgroup_v2_path(proc_self_cgroup: &str) -> Option<&str> {
    proc_self_cgroup.lines().find_map(|l| l.strip_prefix("0::"))
}

fn cgroup_and_ancestors(path: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(path.trim_end_matches('/')), |dir| {
        (!dir.is_empty()).then(|| &dir[..dir.rfind('/').unwrap_or(0)])
    })
}

/// `max` means no limit.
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
/// [`ChunkedRows`].
struct CollectedRow {
    tid: pg_sys::ItemPointerData,
    fval: i64,
    fnull: bool,
}

/// Raises for a vector with a NaN or infinite component, which the
/// native engine cannot encode: pgvector stores finite components
/// only. (A finite vector whose square overflows `f32`, 1e20 per
/// component, is stored: its code has an infinite `rnorm` and a zero
/// `dot`, its keys are NaN, and `total_cmp` sorts them last, so it is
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
    // the same transaction), and the concurrent forms are refused
    // before this.
    let rebuild = crate::pg::reindex_is_processing(idx.oid());
    // SAFETY: `ambuild` holds the table open.
    let (heap_id, owner) =
        unsafe { ((*heap).rd_id, (*(*heap).rd_rel).relowner) };

    // A NULL vector is skipped: nothing to score it against. A NULL
    // filter value is indexed (unfiltered scans return the row) and
    // never matches (`fnull`).
    let filter_kind = filter.as_ref().map(|f| f.kind);
    let mut phases = Phases::start();
    let mut collected = Vec::new();
    let mut vectors = ChunkedRows::new(dim as usize);
    let mut budget = MemoryBudget::new();
    // SAFETY: what `ambuild` was handed.
    unsafe {
        super::heap::build_scan(
            heap,
            index,
            index_info,
            filter_kind,
            |row| {
                let Some(vector) = row.vector() else {
                    return;
                };
                reject_non_finite(&vector, row.tid());
                let (fval, fnull) = match row.filter_value() {
                    Some(value) => (value, false),
                    None => (0, filter_kind.is_some()),
                };
                let bytes = size_of_val(vector.as_slice()) as u64;
                if budget.hold(bytes) {
                    budget.notice_over(collected.len() + 1);
                }
                vectors.push(&vector);
                collected.push(CollectedRow {
                    tid: row.tid(),
                    fval,
                    fnull,
                });
            },
        );
    }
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

    if is_flat {
        if opts.calibration_queries.is_some() && !rebuild {
            notice!(
                "pg_cubelet: calibration_queries is not used: the \
                 index is flat ({total} rows, fewer than \
                 small_n_threshold = {})",
                opts.small_n_threshold
            );
        }
        // A flat index has no record pages and so no stats page: its
        // scan reads the filter column from the heap.
        metapage::write(
            idx,
            &MetaPage {
                tag: metapage::Stored::CURRENT.tag(),
                metric,
                is_flat: true,
                heap_attnum,
                dim,
                n_lists: 0,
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
                target_recall: 0.0,
                total_vectors: total as u32,
                seed: 0,
                centroid_dir_start: INVALID_BLOCK,
                filter_kind,
                filter_heap_attnum,
                stats_start: INVALID_BLOCK,
                inserted_since_build: 0,
            },
        );
        phases.end("write");
        phases.report();
        return (total as f64, total as f64);
    }

    let seed = if opts.seed == 0 {
        derive_seed(idx.oid())
    } else {
        opts.seed as u64
    };
    // Before k-means, so a table of queries that cannot be used fails
    // a CREATE INDEX early.
    let (drawn, queries_source) = if total < calibrate::MIN_ROWS {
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
    let n_lists_requested = if opts.n_lists == 0 {
        kmeans::default_n_lists(total)
    } else {
        opts.n_lists
    };
    // Worker threads for k-means and the assign/encode pass
    // (`options::build_parallelism`).
    let parallelism = crate::engine::options::build_parallelism();

    let (sample, rng) = kmeans::draw_sample(total, seed);
    let sample: Vec<&[f32]> =
        sample.iter().map(|&row| vectors.row(row)).collect();
    let km = KMeans::train_sample(
        &sample,
        dim as usize,
        n_lists_requested,
        metric,
        rng,
        parallelism,
    );
    drop(sample);
    let n_lists = km.centroids.len();
    phases.end("kmeans");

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
    for (i, &count) in list_counts.iter().enumerate() {
        let pc =
            pages::list_page_count(count, code_bytes, has_filter);
        if pc > 0 {
            list_heads[i] = next_block;
            next_block += pc as u32;
        }
    }

    let calibration = calibrate_defaults(
        opts,
        metric,
        seed,
        &vectors,
        &km,
        &lists,
        &assigned,
        parallelism,
        drawn.as_ref(),
    );
    let (
        calib_nprobe,
        calib_pool,
        calib_samples,
        calib_reached,
        calib_recall,
        calib_queries,
    ) = match &calibration {
        Some(c) => (
            c.nprobe,
            c.pool,
            c.samples,
            c.reached,
            c.recall as f32,
            queries_source,
        ),
        None => (0, 0, 0, false, 0.0, QueriesSource::Rows),
    };
    phases.end("calibrate");

    metapage::write(
        idx,
        &MetaPage {
            tag: metapage::Stored::CURRENT.tag(),
            metric,
            is_flat: false,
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
            target_recall: opts.target_recall as f32,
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
        if rows.is_empty() {
            continue;
        }
        write_list_pages(idx, &source, list_heads[i], rows);
    }
    phases.end("write");
    phases.report();

    (total as f64, total as f64)
}

/// The sample the defaults are calibrated on (the `drawn` queries,
/// else table rows), and what it found: `None` below
/// `calibrate::MIN_ROWS`. Says what it chose in a NOTICE.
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
) -> Option<calibrate::Outcome> {
    let started = std::time::Instant::now();
    let built = calibrate::Built {
        metric,
        seed,
        kernel: super::scan::kernel_for_scan(),
        vectors,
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
    };
    let outcome = match drawn {
        Some(drawn) => {
            let queries: Vec<&[f32]> =
                drawn.vectors().iter().map(Vec::as_slice).collect();
            calibrate::calibrate_on(
                &built, &settings, &queries, &interrupt,
            )
        }
        None => calibrate::calibrate(&built, &settings, &interrupt),
    }?;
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
    Some(outcome)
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

/// One worker's share: `rows` assigned to their nearest centroid and
/// encoded against it, with one [`EncodeScratch`] and one [`Code`]
/// for the whole chunk. A cosine index encodes the unit vector (`x /
/// |x|`); the assignment itself uses the stored vector, by
/// [`Metric::partition`].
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
    for &row in rows {
        let cluster = km.assign(row, metric);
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
/// order; layout in [`pages`]).
fn write_list_pages(
    index: Index,
    source: &ListSource<'_>,
    head_block: pg_sys::BlockNumber,
    rows: &[u32],
) {
    let capacity = pages::list_entries_per_page(
        source.code_bytes,
        source.has_filter,
    );
    let n_pages = pages::list_page_count(
        rows.len(),
        source.code_bytes,
        source.has_filter,
    );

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
    // SAFETY: only `ambuild` writes pages here, under `CREATE
    // INDEX`'s exclusive lock on the new relation.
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

    #[test]
    fn budget_is_half_of_memory_or_maintenance_work_mem_capped() {
        assert_eq!(
            budget_bytes(Some(128 << 30), 64 << 20),
            Some(64 << 30)
        );
        assert_eq!(
            budget_bytes(Some(8 << 30), 6 << 30),
            Some(6 << 30)
        );
        assert_eq!(
            budget_bytes(Some(16 << 30), 32 << 30),
            Some(16 << 30)
        );
        assert_eq!(budget_bytes(None, 16 << 30), None);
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
            cgroup_v2_path("0::/system.slice/postgresql.service\n"),
            Some("/system.slice/postgresql.service")
        );
        assert_eq!(cgroup_v2_path("12:memory:/docker/abc\n"), None);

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
