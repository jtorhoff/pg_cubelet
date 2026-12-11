//! `amgettuple` (the IVF probe scan, the small-N exact
//! bootstrap, and the two-mode filtered scan). Every sub-path
//! computes the *entire* answer on the scan's first `amgettuple` call
//! (there is no per-tuple incremental work beyond serving a
//! precomputed, already-sorted `Vec` through a cursor) — see
//! [`amgettuple`]'s own docstring for why that one-shot shape is the
//! actual correctness mechanism, not just a simplification.
//! (Exception: under `cubelet.iterative_scan` (`auto`, the default,
//! `relaxed_order`, `strict_order`) a mode-H scan computes more
//! batches on demand, "Iterative scan" below.)
//!
//! ## Design decision: in-AM full-pool rescore, not `xs_recheckorderby`
//!
//! `IndexScanDesc::xs_recheckorderby` + `xs_orderbyvals` is
//! Postgres's built-in "reorder queue" (`nodeIndexscan.c`): an AM
//! returns *approximate* order-by values, and the executor merges
//! results across index pages, but **only correctly** if every
//! returned value is a valid, provable *lower bound* of the true
//! final distance — that's what lets the executor's priority queue
//! know it's safe to emit a tuple (nothing not-yet-seen can
//! possibly beat it once its lower bound exceeds the queue's current
//! worst candidate). pgvectorscale's SBQ index (the precedent)
//! makes this sound via a real statistical/algebraic bound on its
//! quantized distance. The RaBitQ estimate this module uses
//! (`rabitq::estimate_bits`) is an **unbiased estimator** with a
//! 1.9-sigma error bound, not a sound lower bound — it can land on
//! either side of the true distance — so plumbing it through as
//! `xs_orderbyvals` would violate the reorder queue's invariant
//! and risk **silently wrong `ORDER BY` output**, not just lower
//! recall. The bound only decides when to *stop rescoring* ("Early
//! stop" below), never the order. The documented fallback stands:
//! **rescore the candidate pool with exact fp32 distance before
//! returning anything**, sort those exact distances, and serve the
//! result with `xs_recheckorderby = false` (Postgres trusts our order
//! outright, as it does pgvector's own AMs).
//!
//! ## The `LIMIT`-blindness problem, and why this design never grows a batch
//!
//! `amgettuple` has no visibility into the query's `LIMIT`. Growing
//! anything mid-scan — probing more lists, or exact-rescoring further
//! down an already-ranked pool — risks discovering a candidate whose
//! *true* distance undercuts a row already handed to the executor,
//! silently breaking the "results actually sorted by true distance"
//! guarantee (once a tuple is returned, it can never be un-returned).
//! The only way to guarantee that never happens is to fix the
//! candidate pool *once* (this module's `nprobe`, resolved at build
//! time and stored in the metapage — never widened mid-scan) and
//! fully resolve true distances for the portion of it this scan will
//! ever return before returning the first row.
//!
//! Concretely: `nprobe` lists are probed once; every candidate in
//! them is scored by its RaBitQ estimate (one rotation of the query,
//! one 4-bit prep per probed list, table lookups per record in
//! blocks; `rabitq.rs` has the formulas); the best
//! `rescore_multiplier * ASSUMED_TOP_K` of those (§ below), fewer in
//! `auto`'s first batch once the early stop fires, are exact-rescored
//! from the heap; the result is sorted by exact distance and streamed
//! out. If the query's real `LIMIT` exceeds that fixed pool, a scan
//! under `iterative_scan = off` simply returns fewer rows than asked
//! — the same accepted, documented behavior as pgvector's own
//! `ivfflat` (too few `probes`) or `hnsw` (`ef_search` too small): a
//! smaller result than `LIMIT`, never a wrongly-ordered one.
//! `ASSUMED_TOP_K` is a fixed module constant, not a real `LIMIT` —
//! see its own doc comment for why, and for the investigation this
//! leaves on the table. The default, `auto`, goes on past the pool
//! ("Iterative scan" below).
//!
//! ## Early stop (`cubelet.scan_prune`, on by default)
//!
//! The pool is a cap, not a quota. In the first batch of an `auto`
//! scan, candidates are rescored in estimate order, 32 at a time, and
//! the walk ends when no unseen candidate's lower bound (its key at
//! estimate + 2 x err) is below the k-th best exact key so far, k =
//! max(10, pool / 10). The estimator's own 1.9-sigma bound is too
//! tight for this (it loses true neighbours), hence the wider margin.
//! The walk goes on until `min(pool, ASSUMED_TOP_K)` rows are found,
//! so a `LIMIT` up to 100 is still filled, but only the pool's exact
//! top k is certified: the ranks after it are the rows fetched, in
//! exact order. Rows returned are rows rescored. Only that batch
//! stops early ([`params::early_stop`]): an explicit `off` rescores
//! the whole pool (the 0.9.0 / P1 behaviour: one batch, with a
//! residual `WHERE` the index cannot see filtering what it returns),
//! as does `auto` with `scan_prune` off.
//! `relaxed_order`/`strict_order` never stop early, nor does what
//! `auto` goes on with: a batch returned short would hand the
//! candidates it left out over after farther rows.
//! [`super::blockscan`] has the loop.
//!
//! ## Iterative scan (`cubelet.iterative_scan`)
//!
//! A residual `WHERE` (anything the index cannot push) or a `LIMIT`
//! above the pool leaves the executor asking for more after the first
//! batch.
//!
//! `auto` (the default) serves `off`'s first batch (the calibrated
//! lists, the bounded buffer) with the early stop, so a query it
//! satisfies reads `off`'s top `pool / 10` rows at its cost or less,
//! and keeps the query, the pushed key and the candidates it fetched.
//! If the executor drains the batch and asks
//! for more, [`restart_relaxed`] starts a `relaxed_order` scan from
//! the nearest lists, leaving out every candidate the batch fetched
//! (the rows it returned and those whose row was gone). The batch
//! kept only its best `pool` candidates, so the lists are probed
//! again: that is what a continuation costs over `relaxed_order` from
//! the start. A batch that probed every list and fetched every record
//! they hold has nothing left to find, and starts none.
//!
//! With `relaxed_order`/`strict_order` a mode-H scan answers:
//! [`IvfCont`] keeps the lists ranked on the first call and the
//! estimate-ranked candidates of the lists probed so far. Each time
//! the executor drains a batch `amgettuple` rescores the next
//! pool-sized slice of those candidates (deepen: the residual runs
//! after the pool cut, so the rows it keeps can sit below it)
//! and only when none are left probes the next `nprobe` lists (widen;
//! lists are disjoint, so no visited set). The first batch is the
//! whole pool `off` rescores over the same lists, so any query it
//! satisfies is unchanged when both probe the same lists; the
//! iterative modes default to the 0.9.0 list count
//! (`effective_nprobe`), `off` to the calibrated one.
//!
//! Order holds per batch only (`relaxed_order`: a later batch can
//! hand out a closer row after a farther one); `strict_order` drops
//! the rows closer than the last one handed out — ordered but lossy,
//! like pgvector's; an exact version needs per-list distance bounds
//! in the directory (a format change). `cubelet.max_scan_tuples` caps
//! the exact-rescored rows: the first batch is never cut, a later
//! slice is cut to what the cap leaves. Hitting it, or running out of
//! candidates and lists, ends the scan quietly
//! (`cubelet.last_scan_stats()` says which). Mode L and the flat path
//! already return every qualifying row and ignore all of this.
//!
//! ## The two-mode FILTERED scan
//!
//! When `amrescan` hands this scan an equality scankey on the index's
//! filter column (`am.rs` copies it into `keyData`; `extract_filter`
//! below decodes it), a clustered index picks one of two strategies
//! by estimated selectivity (the build-time [`super::stats`] sketch)
//! against the `cubelet.mode_l_threshold` GUC — overridable outright
//! via `cubelet.force_scan_mode` (the documented estimator escape
//! hatch):
//!
//! - **Mode L** (estimated qualifying fraction <= threshold): walk
//!   EVERY list page collecting the TIDs whose *stored* filter value
//!   matches, then exact-rescore all of them from the heap. Recall
//!   1.0 by construction — the candidate set IS the qualifying set
//!   (modulo text-hash collisions, which the executor recheck
//!   removes; see below). This reads all codes pages but touches no
//!   heap tuple except matches — cheap relative to scoring, per the
//!   plan's exact-scan-dominates-at-1% evidence.
//! - **Mode H** (above threshold): the normal IVF probe path, but
//!   each record's stored filter value is tested BEFORE scoring — the
//!   intersection happens in the codes loop itself — and survivors
//!   rescore from the heap exactly as an unfiltered scan would.
//!
//! Text filter columns store a 64-bit hash (`pages::fnv1a64`), so
//! hash equality only *nominates* a row — every text-filtered scan
//! sets `xs_recheck = true` and the executor re-evaluates the
//! original qual against the fetched heap tuple, discarding
//! collisions. Int filters are exact (`xs_recheck = false`). Rows
//! whose filter column is NULL never match an equality scankey (SQL
//! semantics), in every mode and in the flat bootstrap path alike.
//!
//! The mode actually run is observable: `elog DEBUG1` per filtered
//! scan plus the `cubelet.last_scan_mode()` SQL helper
//! (backend-local; see [`last_scan_mode_name`]) so tests/benchmarks
//! can assert which mode served a query without parsing logs.
//!
//! Scans WITHOUT a filter key — on filtered and unfiltered indexes
//! alike — run the exact unfiltered paths: the per-record filter
//! arrays are never read (the layout math skips over them), so the
//! plain path's behavior is unchanged.

mod directory;
mod exact;
mod filter;
mod ivf;
mod last_scan;
mod mode;
mod params;

pub(crate) use self::{
    directory::cached_directory,
    ivf::{Scorer, kernel_for_scan, tid_of},
    last_scan::{last_scan_mode_name, last_scan_stats},
    mode::planned_filtered_mode,
    params::{ASSUMED_TOP_K, planned_pool_and_nprobe},
};
#[cfg(feature = "pg_test")]
pub(crate) use self::directory::test_corrupt_directory_n_entries;

use pgrx::{
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    prelude::*,
};

use crate::local::{
    blockscan::Candidate, buffer::Index, heap::Heap, metapage,
};

use self::exact::{exact_scan_all, mode_l_scan};
use self::filter::{FilterState, Predicate, extract_filter};
use self::ivf::{IvfCont, ivf_first_batch, restart_relaxed};
use self::last_scan::{
    ScanPath, record_scan_batch, record_scan_capped,
    record_scan_mode, reset_scan_stats,
};
use self::mode::{ScanMode, choose_filtered_mode};

/// `SHOW cubelet.rescore_multiplier`'s default (`0` = no override) —
/// scan-time overrides for the two knobs the build fixes (the pool
/// and the probe count). Both default to a sentinel meaning "no
/// override, use what the build put in the metapage/reloptions";
/// setting either lets `SET` (session-, or even query-scoped via `SET
/// LOCAL`) sweep the knob across a whole benchmark run with zero
/// `REINDEX`s. Not a substitute for real `LIMIT` propagation (no such
/// `IndexAmRoutine` hook exists — see `ASSUMED_TOP_K`'s own rustdoc).
static RESCORE_MULTIPLIER_OVERRIDE: GucSetting<i32> =
    GucSetting::<i32>::new(0);
/// `SHOW cubelet.scan_fraction`'s default — overrides the probe count
/// the index calibrated at build (`MetaPage::default_nprobe`), at
/// SCAN time: `0.0` means "use the index's own", any value in `(0.0,
/// 1.0]` recomputes `nprobe = clamp(ceil(fraction * n_lists), 1,
/// n_lists)` fresh, per scan, from the CURRENT directory size —
/// letting a sweep vary this without rebuilding the list pages the
/// fraction has no other effect on.
static SCAN_FRACTION_OVERRIDE: GucSetting<f64> =
    GucSetting::<f64>::new(0.0);
/// `SHOW cubelet.scan_prune`'s default: whether the first batch of an
/// `auto` native scan stops rescoring once the error bound shows that
/// no remaining candidate can enter the top rows
/// (`blockscan::rescore_progressive`).
static SCAN_PRUNE: GucSetting<bool> = GucSetting::<bool>::new(true);
/// `SHOW cubelet.mode_l_threshold`'s default — the two-mode filtered
/// scan's selectivity boundary (module docstring): estimated
/// qualifying fraction at or below this runs mode L (filter-first
/// exact), above it mode H (IVF probe + in-loop filter). 0.01: mode
/// L's cost grows with the matching rows (1M x 768-d: 76 ms at 1%,
/// 137 ms at 2%; mode H about 20 ms), and below 1% mode H's recall
/// fell to 0.914 on a correlated key.
static MODE_L_THRESHOLD: GucSetting<f64> =
    GucSetting::<f64>::new(0.01);
/// `SHOW cubelet.force_scan_mode`'s default — `'auto'` (use the
/// estimator + threshold), `'l'`, or `'h'`. The documented fallback
/// if the stats sketch proves unsound for some corpus (see
/// `super::stats`'s accuracy-limits section), and the lever the
/// mode-boundary sweeps drive directly.
static FORCE_SCAN_MODE: GucSetting<Option<std::ffi::CString>> =
    GucSetting::<Option<std::ffi::CString>>::new(Some(c"auto"));

/// Registers this module's scan-time GUCs — called from
/// `am::init_gucs`.
pub(crate) fn init_gucs() {
    GucRegistry::define_int_guc(
        c"cubelet.rescore_multiplier",
        c"Overrides every pg_cubelet index's rescore pool (this \
          times 100 rows) for scans in this session (0 = no \
          override: each index's own rescore_multiplier reloption, \
          else the pool its build calibrated).",
        c"",
        &RESCORE_MULTIPLIER_OVERRIDE,
        0,
        1000,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"cubelet.scan_fraction",
        c"Overrides every pg_cubelet index's IVF probe fraction \
          (nprobe / n_lists) for scans in this session (0.0 = no \
          override: unfiltered scans use each index's own calibrated \
          nprobe, iterative scans 4 / sqrt(n_lists), and FILTERED \
          mode-H scans an automatically ramped fraction — min(0.5, \
          16 / sqrt(n_lists)), already 0.5 up to about 1000 lists, \
          so a pushed key gains here only above 0.5 — since in-loop \
          filtering makes extra probed lists nearly free; any \
          explicit value here wins).",
        c"",
        &SCAN_FRACTION_OVERRIDE,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"cubelet.scan_prune",
        c"Whether the first batch of an auto native scan stops \
          rescoring once the estimator's error bound shows that no \
          remaining candidate can enter the top rows of the pool \
          (on); off rescores the whole pool (rescore_multiplier x \
          100 rows), as pg_pinecone 0.9 did. An explicit \
          iterative_scan = off always rescores the whole pool.",
        c"",
        &SCAN_PRUNE,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"cubelet.mode_l_threshold",
        c"Estimated filter selectivity at or below which a filtered \
          pg_cubelet scan uses mode L (filter-first exact scan, \
          recall 1.0) instead of mode H (IVF probe with in-loop \
          filtering).",
        c"",
        &MODE_L_THRESHOLD,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_string_guc(
        c"cubelet.force_scan_mode",
        c"Forces every filtered pg_cubelet scan's mode: 'auto' \
          (selectivity estimate vs cubelet.mode_l_threshold), 'l', \
          or 'h'.",
        c"",
        &FORCE_SCAN_MODE,
        GucContext::Userset,
        GucFlags::default(),
    );
}

pub(crate) fn scan_prune() -> bool {
    SCAN_PRUNE.get()
}

impl LocalScanState {
    /// Whether the executor must recheck the rows this scan returns:
    /// text-hash filters are candidate tests, not proofs (module
    /// docstring); int filters and unfiltered scans are exact.
    pub(crate) fn recheck(&self) -> bool {
        self.recheck
    }
}

pub(crate) struct LocalScanState {
    /// `(heap TID, exact distance)`, sorted ascending — the current
    /// batch: the entire answer (every path but an iterative
    /// mode-H scan), else the latest of its batches. First
    /// computed by the first `amgettuple` call of each rescan.
    results: Option<Vec<(pg_sys::ItemPointerData, f32)>>,
    cursor: usize,
    /// Whether every tuple this scan returns must be
    /// executor-rechecked against the original quals — true
    /// exactly for text-hash filters (module docstring).
    recheck: bool,
    /// What an iterative mode-H scan needs to probe the lists its
    /// first batch left unprobed; `None` under `off`, for the
    /// complete paths (mode L, flat) and once the scan is over.
    /// Boxed: it dwarfs the rest of the state.
    cont: Option<Box<IvfCont>>,
    /// `auto`: what the scan needs to go on as `relaxed_order` once
    /// the executor drains the first batch (`off`'s); `None` under
    /// every other setting, on the complete paths and once started.
    restart: Option<Box<Restart>>,
}

/// What an `auto` scan keeps after its first batch: the query and
/// pushed key to restart from, and the candidates the batch fetched,
/// found or not (the restart leaves them out; they count against
/// `cubelet.max_scan_tuples`).
struct Restart {
    query: Vec<f32>,
    pred: Option<Predicate>,
    fetched: Vec<Candidate>,
}

impl LocalScanState {
    pub(crate) fn new() -> Self {
        LocalScanState {
            results: None,
            cursor: 0,
            recheck: false,
            cont: None,
            restart: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.results = None;
        self.cursor = 0;
        self.recheck = false;
        self.cont = None;
        self.restart = None;
    }
}

/// The scan descriptor `amgettuple` gets, as safe views.
pub(crate) struct Scan<'a> {
    index: Index<'a>,
    heap: Heap<'a>,
    keys: &'a [pg_sys::ScanKeyData],
    order_by: &'a pg_sys::ScanKeyData,
}

impl Scan<'_> {
    /// # Safety
    /// `scan` is the descriptor Postgres handed `amgettuple`, with
    /// the one ORDER BY key `ambeginscan` requires.
    pub(crate) unsafe fn from_raw(
        scan: pg_sys::IndexScanDesc
    ) -> Self {
        // SAFETY: the caller's.
        unsafe {
            let nkeys = (*scan).numberOfKeys as usize;
            Scan {
                index: Index::from_raw((*scan).indexRelation),
                heap: Heap::from_raw(
                    (*scan).heapRelation,
                    (*scan).xs_snapshot,
                ),
                keys: if nkeys == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts((*scan).keyData, nkeys)
                },
                order_by: &*(*scan).orderByData,
            }
        }
    }

    /// The query vector, `None` for NULL (which matches nothing).
    fn query(&self) -> Option<Vec<f32>> {
        (self.order_by.sk_flags & pg_sys::SK_ISNULL as i32 == 0).then(
            || {
                // SAFETY: the opclass's ordering operator takes a
                // `vector`.
                unsafe {
                    crate::vector::parse(self.order_by.sk_argument)
                }
                .unwrap_or_else(|malformed| {
                    malformed.raise(
                        "the query vector",
                        "pass the query as a vector, e.g. \
                         '[1,2,3]'::vector",
                    )
                })
            },
        )
    }
}

/// The `amgettuple` body — see module docstring for the
/// compute-then-stream design, the two-mode filtered dispatch and the
/// iterative continuation.
/// Returns the next heap TID, `None` when the scan is over; whether
/// the executor must recheck it is [`LocalScanState::recheck`].
pub(crate) fn amgettuple(
    scan: &Scan<'_>,
    state: &mut LocalScanState,
) -> Option<pg_sys::ItemPointerData> {
    if state.results.is_none() {
        state.cont = None;
        state.restart = None;
        reset_scan_stats();
        let results = match scan.query() {
            // A NULL query vector matches nothing.
            None => Vec::new(),
            Some(query) => {
                let (index, heap) = (scan.index, scan.heap);
                let meta = metapage::read(index);
                // Every path below indexes into per-record data sized
                // by `meta.dim` (the rotation's padding, the exact-
                // distance loops, the flat bootstrap's heap vectors)
                // with no bounds check of its own — in a release
                // build, the distance kernels'
                // `debug_assert_eq!(a.len(), b.len())` compiles out
                // entirely, so a mismatched query would either panic
                // (debug) or silently truncate to the shorter length
                // and score garbage (release), neither of which is an
                // error a caller could act on. Checked once, here,
                // before any scan path runs — mirrors pgvector's own
                // `vector_l2_ops` etc. distance functions, which
                // raise exactly this message (`vector.c`) for a query
                // vector of the wrong dimension.
                if query.len() != meta.dim as usize {
                    crate::errors::bad_data(format!(
                        "pg_cubelet: different vector dimensions {} \
                         and {}",
                        meta.dim,
                        query.len()
                    ))
                    .hint(format!(
                        "pass a query vector of {} elements",
                        meta.dim
                    ))
                    .raise();
                }
                let filter = extract_filter(scan.keys, &meta);
                state.recheck = matches!(
                    filter,
                    FilterState::Match(p) if p.recheck
                );

                match (&filter, meta.is_flat) {
                    (_, true) => {
                        record_scan_mode(ScanPath::Flat);
                        let rows = exact_scan_all(
                            heap, &meta, &query, &filter,
                        );
                        record_scan_batch(rows.len() as u64);
                        rows
                    }
                    (FilterState::None, false) => {
                        record_scan_mode(ScanPath::H);
                        ivf_first_batch(
                            state, index, heap, &meta, query, None,
                        )
                    }
                    (FilterState::MatchNothing, false) => {
                        // Trivially exact: nothing can match.
                        // Recorded as L (the exact mode) for the
                        // observability helper.
                        record_scan_mode(ScanPath::L);
                        Vec::new()
                    }
                    (FilterState::Match(pred), false) => {
                        match choose_filtered_mode(index, &meta, pred)
                        {
                            ScanMode::L => {
                                record_scan_mode(ScanPath::L);
                                let rows = mode_l_scan(
                                    index, heap, &meta, &query, pred,
                                );
                                record_scan_batch(rows.len() as u64);
                                rows
                            }
                            ScanMode::H => {
                                record_scan_mode(ScanPath::H);
                                let pred = Some(*pred);
                                ivf_first_batch(
                                    state, index, heap, &meta, query,
                                    pred,
                                )
                            }
                        }
                    }
                }
            }
        };
        state.results = Some(results);
        state.cursor = 0;
    }

    loop {
        let results =
            state.results.as_ref().expect("just populated above");
        if state.cursor < results.len() {
            let (tid, _dist) = results[state.cursor];
            state.cursor += 1;
            return Some(tid);
        }
        // The executor drained the batch and still wants rows. An
        // iterative scan probes more lists (a batch may come back
        // empty: keep going); anything else is over.
        let batch = next_iterative_batch(scan, state)?;
        state.results = Some(batch);
        state.cursor = 0;
    }
}

/// The next batch of an iterative scan, or `None` when it is over:
/// every candidate rescored and every list probed, or
/// `cubelet.max_scan_tuples` rescored rows reached (a quiet end,
/// recorded for `cubelet.last_scan_stats()`). The first call of an
/// `auto` scan starts the `relaxed_order` scan it goes on as
/// ([`restart_relaxed`]).
fn next_iterative_batch(
    scan: &Scan<'_>,
    state: &mut LocalScanState,
) -> Option<Vec<(pg_sys::ItemPointerData, f32)>> {
    // `auto`: the executor drained the first batch (`off`'s) and
    // wants more.
    if state.cont.is_none()
        && let Some(restart) = state.restart.take()
    {
        state.cont =
            Some(Box::new(restart_relaxed(scan.index, *restart)));
    }
    let cont = state.cont.as_mut()?;
    if cont.exhausted() {
        state.cont = None;
        return None;
    }
    let left = cont.cands.len() - cont.rescored_upto;
    if cont.rescored >= cont.cap {
        record_scan_capped();
        pgrx::debug1!(
            "pg_cubelet: iterative scan stopped by \
             cubelet.max_scan_tuples ({}): {} rows rescored, {left} \
             candidates and {} of {} lists unprobed",
            cont.cap,
            cont.rescored,
            cont.heads.len() - cont.next,
            cont.heads.len()
        );
        state.cont = None;
        return None;
    }
    pgrx::check_for_interrupts();
    let step = cont.nprobe.max(1);
    let mut batch = cont.next_batch(scan.index, scan.heap, step);
    cont.settle(&mut batch);
    pgrx::debug1!(
        "pg_cubelet: iterative scan batch: {} rows, {} rescored so \
         far, {left} candidates were left, {} of {} lists probed",
        batch.len(),
        cont.rescored,
        cont.next,
        cont.heads.len()
    );
    Some(batch)
}
