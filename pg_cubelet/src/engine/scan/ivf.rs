//! The IVF probe: scoring list pages by RaBitQ codes, the rescore,
//! and an iterative scan's continuation.

use std::sync::atomic::{AtomicBool, Ordering};

use pgrx::prelude::*;

use crate::am::{iterative_scan, max_scan_tuples};
use crate::gucs::IterativeScan;
use crate::engine::{
    blockscan::{
        self, CandBuf, Candidate, Plan, ScanCounters, Scoring,
        nan_last,
    },
    buffer::{Index, Lock},
    heap::Heap,
    kernel::{self, Kernel},
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::{
        Metric, exact_distance, exact_key, first_non_finite,
        key_to_distance, normalise_into,
    },
    pages::{Geometry, ListPage},
    rabitq::{self, QueryPrep},
    rotation::Rotation,
};

use super::directory::cached_directory;
use super::filter::Predicate;
use super::last_scan::{
    record_lists_probed, record_scan_batch, record_scan_counters,
    record_scan_deepened,
};
use super::{ScanState, Restart, scan_prune};
use super::params::{
    ASSUMED_TOP_K, early_stop, effective_nprobe, effective_pool,
};

/// The estimator's per-scan state: the query as the metric scores it,
/// its rotation, the kernel and one reusable [`QueryPrep`]. Built
/// once per scan; [`prepare`](Self::prepare) refills the prep for
/// each probed list. Owned (nothing points into the relcache), so an
/// iterative scan can keep it between `amgettuple` calls.
pub(crate) struct Scorer {
    pub(super) metric: Metric,
    pub(super) seed: u64,
    kernel: Kernel,
    /// `q`, or `q / |q|` for cosine (the unit vector the codes are
    /// scored against).
    q: Vec<f32>,
    /// `P^T q`, once per scan.
    ptq: Vec<f32>,
    prep: QueryPrep,
}

impl Scorer {
    pub(super) fn new(
        meta: &MetaPage,
        query: &[f32],
    ) -> Scorer {
        if let Some(at) = first_non_finite(query) {
            crate::errors::bad_data(format!(
                "pg_cubelet: the query vector has a non-finite \
                 value (NaN or Infinity) in component {}",
                at + 1
            ))
            .hint("pass a query vector with finite components")
            .raise();
        }
        let rotation = Rotation::new(meta.seed, meta.dim as usize);
        Scorer::build(
            meta.metric,
            meta.seed,
            kernel_for_scan(),
            &rotation,
            query,
        )
    }

    /// The estimator state for a finite `query` against an index of
    /// this `metric` and `seed`, whose `rotation` the caller
    /// built once. It reads no Postgres state, so the build's
    /// calibration scores its sample queries with it on worker
    /// threads: the same arithmetic as a scan's.
    pub(crate) fn build(
        metric: Metric,
        seed: u64,
        kernel: Kernel,
        rotation: &Rotation,
        query: &[f32],
    ) -> Scorer {
        let q = if metric == Metric::Cosine {
            let mut unit = Vec::new();
            normalise_into(query, &mut unit);
            unit
        } else {
            query.to_vec()
        };
        let ptq = rotation.apply(&q);
        Scorer {
            metric,
            seed,
            kernel,
            q,
            ptq,
            prep: QueryPrep::new(rotation.padded()),
        }
    }

    /// Fills the prep for list number `list`, whose centroid is `c`
    /// (rotated: `ptc`): the form with the smaller error scale
    /// for IP and cosine, the centred one for L2.
    pub(crate) fn prepare(
        &mut self,
        list: u32,
        c: &[f32],
        ptc: &[f32],
    ) {
        rabitq::prepare_query_into(
            &mut self.prep,
            self.metric,
            &self.q,
            &self.ptq,
            c,
            ptc,
            self.seed,
            list,
        );
    }

    /// How a page's blocks are scored against the list last
    /// [`prepare`](Self::prepare)d; `with_lo` computes the
    /// pruning bound too.
    pub(crate) fn scoring(
        &self,
        with_lo: bool,
    ) -> Scoring<'_> {
        Scoring {
            kernel: self.kernel,
            prep: &self.prep,
            metric: self.metric,
            dp: self.ptq.len(),
            with_lo,
        }
    }

    /// The key (estimated distance, ascending is better) of one
    /// stored record, against the list
    /// last [`prepare`](Self::prepare)d: `code` is its `D / 64`
    /// words, `dot`, `rnorm` and `rc` its stored scalars. What a
    /// scan ranks its candidates by.
    #[inline]
    pub(crate) fn key(
        &self,
        code: &[u64],
        dot: f32,
        rnorm: f32,
        rc: f32,
    ) -> f32 {
        let (est, _err) =
            rabitq::estimate_bits(self.kernel, &self.prep, code, dot);
        rabitq::key_from_parts(
            self.metric,
            &self.prep,
            rnorm,
            rc,
            est,
        )
    }
}

/// The popcount kernel of this backend. It also logs the rejected
/// paths ([`report_rejected_paths`]), so main thread only.
pub(crate) fn kernel_for_scan() -> Kernel {
    report_rejected_paths();
    Kernel::detect()
}

/// Logs once per backend any SIMD path that failed its check
/// against the scalar one (none on healthy hardware). Index scans,
/// IVF builds (calibration) and inserts call it, and builds and
/// inserts again once done. A conversion (f16, f8unit) checks
/// itself when first used and is not checked here: most backends
/// never convert, and one that did is reported by the next call.
/// Main thread only (`pgrx::log!`).
pub(crate) fn report_rejected_paths() {
    static KERNELS: AtomicBool = AtomicBool::new(false);
    static F16: AtomicBool = AtomicBool::new(false);
    static F8UNIT: AtomicBool = AtomicBool::new(false);
    // `None` until the conversion's check has run; then the path it
    // rejected, if any.
    type Checked = fn() -> Option<Option<&'static str>>;
    let conversions: [(&AtomicBool, &str, Checked); 2] = [
        (&F16, "f16 conversion", crate::vector::halves_cpu_checked),
        (
            &F8UNIT,
            "f8unit conversion",
            crate::vector::unorm8_cpu_checked,
        ),
    ];
    let mut rejected = Vec::new();
    // Plain loads on the insert path once all are reported.
    if !KERNELS.load(Ordering::Relaxed) {
        // Run the checks before taking the flag: one that panics
        // leaves it for the next call.
        let scan =
            kernel::rejected().iter().map(|i| ("scan", i.name()));
        let distance = crate::engine::distance::Kernel::rejected()
            .iter()
            .map(|k| ("distance", k.name()));
        let found: Vec<_> = scan.chain(distance).collect();
        if !KERNELS.swap(true, Ordering::Relaxed) {
            rejected.extend(found);
        }
    }
    for (reported, what, checked) in conversions {
        if let Some(name) = conversion_to_report(reported, checked) {
            rejected.push((what, name));
        }
    }
    for line in rejection_lines(&rejected) {
        pgrx::log!("{line}");
    }
}

/// A conversion's rejected path to log, once: `checked` gives
/// `None` until its check has run, then the path it rejected, if
/// any. `reported` is set by the first answer, so `checked` is not
/// asked again.
fn conversion_to_report(
    reported: &AtomicBool,
    checked: impl FnOnce() -> Option<Option<&'static str>>,
) -> Option<&'static str> {
    if reported.load(Ordering::Relaxed) {
        return None;
    }
    let rejected = checked()?;
    if reported.swap(true, Ordering::Relaxed) {
        return None;
    }
    rejected
}

/// The log line of each rejected `(what, name)` path.
fn rejection_lines(rejected: &[(&str, &str)]) -> Vec<String> {
    rejected
        .iter()
        .map(|(what, name)| {
            format!(
                "pg_cubelet: the {name} {what} path disagrees with \
                 the scalar one and is not used"
            )
        })
        .collect()
}

/// Walks one list's chain, handing each page to
/// [`blockscan::scan_page`] to score against the prepared list.
///
/// `filter` is mode H's pushed key range: a record whose filter value
/// is NULL or outside it is skipped before scoring (a block with no
/// passing record is not scored). `None` never reads the filter
/// arrays.
fn scan_list(
    index: Index,
    head_block: pg_sys::BlockNumber,
    meta: &MetaPage,
    scoring: &Scoring<'_>,
    filter: Option<(i64, i64)>,
    buf: &mut CandBuf,
    counters: &mut ScanCounters,
) {
    // Worked out once per list: every page of an index has the same
    // geometry. A width the metapage validation let through cannot
    // fail it.
    let geometry =
        match Geometry::checked(meta.code_bytes(), meta.has_filter())
        {
            Ok(geometry) => geometry,
            Err(problem) => crate::errors::corrupt!(
                index,
                "pg_cubelet: corrupt metapage — {problem}"
            ),
        };
    let max_hops = metapage::max_chain_hops(index);
    let mut hops = 0u64;
    let mut block = head_block;
    while block != INVALID_BLOCK {
        // Cancellable during a long walk; the hop count stops a
        // cyclic chain.
        check_for_interrupts();
        hops += 1;
        if hops > max_hops {
            crate::errors::corrupt!(
                index,
                "pg_cubelet: list page chain exceeds the relation's \
                 own block count — cyclic or corrupt chain"
            );
        }
        let page = index.read(block, Lock::Share);
        let list_page =
            match ListPage::parse_with(page.contents(), &geometry) {
                Ok(list_page) => list_page,
                Err(problem) => {
                    drop(page);
                    crate::errors::corrupt!(
                        index,
                        "pg_cubelet: corrupt list page at block \
                         {block} — {problem}"
                    )
                }
            };
        blockscan::scan_page(
            &list_page, scoring, filter, buf, counters,
        );
        block = list_page.next_block;
    }
}

/// A stored `(block, offset)` as the executor's TID.
pub(crate) fn tid_of(
    (block, offset): (u32, u16)
) -> pg_sys::ItemPointerData {
    // `ItemPointerSet`'s stores.
    pg_sys::ItemPointerData {
        ip_blkid: pg_sys::BlockIdData {
            bi_hi: (block >> 16) as u16,
            bi_lo: block as u16,
        },
        ip_posid: offset,
    }
}

/// Rescores `tids` exactly from the heap (an invisible tuple drops
/// out), sorted by distance.
pub(super) fn rescore_and_sort(
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    tids: impl Iterator<Item = pg_sys::ItemPointerData>,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let mut fetch = heap.fetch();
    // One scratch for the whole rescore: a fetch allocates nothing
    // (`heap::Fetch::vector_into`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let mut rescored = Vec::new();
    for tid in tids {
        // A batch is up to a pool of heap fetches, and an iterative
        // scan runs several per `amgettuple`: stay cancellable.
        check_for_interrupts();
        if fetch.vector_into(tid, meta.heap_attnum, &mut scratch) {
            rescored.push((
                tid,
                exact_distance(meta.metric, query, &scratch),
            ));
        }
    }
    drop(fetch);

    // `total_cmp`: a NaN distance sorts last instead of aborting.
    rescored.sort_by(|a, b| a.1.total_cmp(&b.1));
    rescored
}

/// The progressive rescore of `cands` (sorted by estimate): the heap
/// behind [`blockscan::rescore_progressive`]. Returns what it fetched
/// (indices into `cands`) and the rows it found with their exact
/// distances, nearest first. The early stop compares keys, which for
/// L2 are squared distances (`exact_key`), so `tau` and a candidate's
/// bound are in one unit.
fn rescore_candidates(
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    cands: &[Candidate],
    plan: &Plan,
    prune: bool,
) -> (blockscan::Outcome, Vec<(pg_sys::ItemPointerData, f32)>) {
    let mut fetch = heap.fetch();
    // One scratch for the whole rescore (`heap::Fetch::vector_into`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let outcome = blockscan::rescore_progressive(
        cands,
        plan,
        prune,
        &mut |c| {
            // A batch is up to a pool of heap fetches, and an
            // iterative scan runs several per `amgettuple`: stay
            // cancellable.
            check_for_interrupts();
            fetch
                .vector_into(
                    tid_of(c.tid),
                    meta.heap_attnum,
                    &mut scratch,
                )
                .then(|| exact_key(meta.metric, query, &scratch))
        },
    );
    drop(fetch);

    let mut rows: Vec<(pg_sys::ItemPointerData, f32)> = outcome
        .found
        .iter()
        .map(|&(i, key)| {
            (tid_of(cands[i].tid), key_to_distance(meta.metric, key))
        })
        .collect();
    // `nan_last`, never `partial_cmp().expect(...)`: a NaN exact
    // distance sorts last (whatever its sign), not an aborted
    // scan. Equal distances (f32 repeats at this scale) go by
    // TID, so the order does not depend on the order the
    // candidates were fetched in (the early stop changes it).
    rows.sort_by(|a, b| {
        nan_last(a.1, b.1).then_with(|| {
            pgrx::itemptr::item_pointer_get_both(a.0)
                .cmp(&pgrx::itemptr::item_pointer_get_both(b.0))
        })
    });
    (outcome, rows)
}

/// What an iterative mode-H scan carries between `amgettuple` calls:
/// the lists ranked once on the first call, the position of the next
/// unprobed one, the probed lists' candidates not yet rescored, and
/// everything a batch needs. All OWNED: no buffer stays pinned
/// (`scan_list` releases per page).
pub(super) struct IvfCont {
    pub(super) meta: MetaPage,
    pub(super) query: Vec<f32>,
    scorer: Scorer,
    /// `(list number, head block)` of the non-empty lists, nearest
    /// centroid first. Lists are disjoint, so a list probed once
    /// never comes back: no visited set, no duplicates.
    pub(super) heads: Vec<(u32, pg_sys::BlockNumber)>,
    /// Position in `heads` of the next unprobed list.
    pub(super) next: usize,
    /// The non-empty lists of the index, `heads.len()` but for
    /// `off`, which keeps only `nprobe`.
    pub(super) n_lists: usize,
    /// The last probe kept every record it scanned (the bounded
    /// buffer dropped none).
    kept_all: bool,
    /// Lists in the first batch (`effective_nprobe`); a continuation
    /// batch probes as many again.
    pub(super) nprobe: usize,
    pub(super) pred: Option<Predicate>,
    /// Rows exact-rescored per batch ([`effective_pool`]).
    pub(super) pool: usize,
    /// `cubelet.max_scan_tuples`: no batch starts once this many
    /// rows have been rescored, and a slice is cut to what is left.
    pub(super) cap: u64,
    pub(super) rescored: u64,
    /// A batch was served: every later slice is cut to what the cap
    /// leaves, even when the first batch rescored nothing.
    past_first: bool,
    /// Estimated candidates of the lists probed last,
    /// `cands[..rescored_upto]` already rescored; the rest is
    /// partitioned slice by slice as needed.
    pub(super) cands: Vec<Candidate>,
    pub(super) rescored_upto: usize,
    /// `strict_order`: rows closer than `last_dist`, the last
    /// distance handed out, are dropped from later batches.
    strict: bool,
    last_dist: f32,
    /// A scan under `iterative_scan = off` (and `auto`'s first
    /// batch) keeps the best `pool` candidates by estimate while
    /// it scans; an iterative one keeps them all, since it deepens
    /// past any pool, and rescores every batch whole: the early
    /// stop leaves out candidates a batch cannot serve in order,
    /// and a later batch would hand them out after farther rows.
    bounded: bool,
    /// The batch stops its rescore early ([`early_stop`]): `auto`'s
    /// first batch only.
    prune: bool,
    /// Sorted heap TIDs of the candidates an `auto` scan's first
    /// batch fetched; the restart leaves them out. Empty for
    /// every other scan.
    skip: Vec<(u32, u16)>,
}

impl IvfCont {
    /// Mode-H IVF probe setup (`scan` module docs have the design):
    /// rotates the query and ranks the lists, ready for
    /// [`IvfCont::next_batch`]. `prune` is [`early_stop`] for the
    /// setting `mode` was resolved from.
    fn begin(
        index: Index,
        meta: &MetaPage,
        query: Vec<f32>,
        pred: Option<Predicate>,
        mode: IterativeScan,
        prune: bool,
    ) -> Self {
        debug_assert_ne!(
            mode,
            IterativeScan::Auto,
            "the caller resolves `auto`"
        );
        // The query's rotation (`P^T q`), the kernel and the prep
        // buffers: once per scan — never recomputed
        // per candidate or per list.
        let scorer = Scorer::new(meta, &query);

        let directory = cached_directory(index, meta);

        // Score every centroid (`n_lists` is about `sqrt(rows)`).
        // Empty lists go before ranking: a probe slot spent on one
        // returns nothing, and at `nprobe = 1` would return no rows
        // at all.
        let mut ranked_lists: Vec<(usize, f32)> = (0..directory
            .n_entries())
            .filter(|&i| directory.list_head(i) != INVALID_BLOCK)
            .map(|i| {
                (
                    i,
                    exact_distance(
                        meta.metric,
                        &query,
                        directory.centroid(i),
                    ),
                )
            })
            .collect();
        // `total_cmp`: a NaN centroid distance ranks last.
        ranked_lists.sort_by(|a, b| a.1.total_cmp(&b.1));

        let nprobe = effective_nprobe(
            meta,
            directory.n_entries(),
            pred.is_some(),
            mode != IterativeScan::Off,
        );
        // `off` never probes past the first `nprobe` lists.
        let keep = if mode == IterativeScan::Off {
            nprobe
        } else {
            ranked_lists.len()
        };
        let heads = ranked_lists
            .iter()
            .take(keep)
            .map(|&(i, _)| (i as u32, directory.list_head(i)))
            .collect();
        IvfCont {
            meta: *meta,
            query,
            scorer,
            heads,
            next: 0,
            n_lists: ranked_lists.len(),
            kept_all: true,
            nprobe,
            pred,
            pool: effective_pool(meta, pred.is_some()),
            cap: max_scan_tuples(),
            rescored: 0,
            past_first: false,
            cands: Vec::new(),
            rescored_upto: 0,
            strict: mode == IterativeScan::StrictOrder,
            last_dist: f32::NEG_INFINITY,
            bounded: mode == IterativeScan::Off,
            prune,
            skip: Vec::new(),
        }
    }

    /// Probes the next `n_lists` lists (RaBitQ-estimated candidates,
    /// with the optional in-loop filter intersection) into
    /// `cands`. The directory is fetched from the cache here (a later
    /// `amgettuple` may find it evicted and read again): each list's
    /// prep needs its centroid and the cached `P^T c`.
    pub(super) fn probe(
        &mut self,
        index: Index,
        n_lists: usize,
    ) {
        debug_assert!(
            self.cands.is_empty() && self.rescored_upto == 0
        );
        let end =
            self.next.saturating_add(n_lists).min(self.heads.len());
        let directory = cached_directory(index, &self.meta);
        let mut buf = if self.bounded {
            CandBuf::best(self.pool)
        } else {
            CandBuf::unbounded()
        };
        let mut counters = ScanCounters::default();
        let filter = self.pred.map(|p| (p.lo, p.hi));
        for &(list, head) in &self.heads[self.next..end] {
            debug_assert_ne!(
                head, INVALID_BLOCK,
                "empty lists filtered before ranking"
            );
            let entry = list as usize;
            self.scorer.prepare(
                list,
                directory.centroid(entry),
                directory.rotated(entry),
            );
            let scoring =
                self.scorer.scoring(self.prune && self.bounded);
            scan_list(
                index,
                head,
                &self.meta,
                &scoring,
                filter,
                &mut buf,
                &mut counters,
            );
        }
        self.cands = buf.into_candidates();
        self.kept_all = self.cands.len() as u64 == counters.scanned;
        drop_seen(&mut self.cands, &self.skip);
        record_scan_counters(&counters);
        record_lists_probed(end - self.next);
        self.next = end;
    }

    /// Every candidate rescored and every list probed.
    pub(super) fn exhausted(&self) -> bool {
        self.rescored_upto >= self.cands.len()
            && self.next >= self.heads.len()
    }

    /// The next batch, exact-rescored, best first: the next `pool`
    /// candidates of the probed lists by estimated distance
    /// (deepen), or once none are left the best `pool` of the
    /// next `n_lists` lists (widen).
    pub(super) fn next_batch(
        &mut self,
        index: Index,
        heap: Heap,
        n_lists: usize,
    ) -> Vec<(pg_sys::ItemPointerData, f32)> {
        if self.rescored_upto < self.cands.len() {
            record_scan_deepened();
        } else {
            self.probe(index, n_lists);
        }

        let from = self.rescored_upto;
        let left = self.cands.len() - from;
        let mut take = left.min(self.pool);
        // The first batch is never cut by the cap; a later slice
        // stops at it.
        if self.past_first {
            take = take
                .min(self.cap.saturating_sub(self.rescored) as usize);
        }
        self.past_first = true;
        // Only the slice's membership matters (it is rescored and
        // re-sorted below), so partition in O(n) rather than
        // sort. `nan_last`: a NaN estimate lands on the worse
        // side instead of panicking.
        if take > 0 && take < left {
            self.cands[from..]
                .select_nth_unstable_by(take - 1, |a, b| {
                    nan_last(a.est, b.est)
                });
        }
        // `auto`'s first batch stops its rescore early (module
        // docs of `blockscan`); `off` and an
        // iterative scan rescore every slice whole.
        let prune = self.prune && self.bounded;
        // An empty probe step (a pushed key rejected every
        // record) opens no heap fetch.
        let rows = if take == 0 {
            record_scan_batch(0);
            Vec::new()
        } else {
            let slice = &mut self.cands[from..from + take];
            // The early stop walks the slice best estimate first;
            // a whole slice needs no order.
            if prune {
                slice.sort_by(|a, b| nan_last(a.est, b.est));
            }
            let plan = Plan::for_pool(self.pool, ASSUMED_TOP_K);
            let (outcome, rows) = rescore_candidates(
                heap,
                &self.meta,
                &self.query,
                slice,
                &plan,
                prune,
            );
            // The fetched candidates go to the front, in order:
            // what is left of the slice is what a
            // deeper batch rescores first.
            for (to, &at) in outcome.fetched.iter().enumerate() {
                slice.swap(to, at);
            }
            self.rescored_upto = from + outcome.fetched.len();
            self.rescored += outcome.fetched.len() as u64;
            record_scan_batch(outcome.fetched.len() as u64);
            rows
        };
        // A bounded (`off`) batch is the first and only one, and
        // an `auto` scan carries the candidates it
        // fetched over to its restart.
        if !self.bounded && self.rescored_upto == self.cands.len() {
            self.cands = Vec::new();
            self.rescored_upto = 0;
        }
        rows
    }

    /// `strict_order`: drops the rows of a freshly sorted batch that
    /// are closer than the last distance handed out, then
    /// remembers this batch's last one (never a NaN). Without it
    /// every batch is served as it is.
    pub(super) fn settle(
        &mut self,
        batch: &mut Vec<(pg_sys::ItemPointerData, f32)>,
    ) {
        if !self.strict {
            return;
        }
        let dropped = batch.partition_point(|r| {
            nan_last(r.1, self.last_dist).is_lt()
        });
        batch.drain(..dropped);
        if let Some(&(_, dist)) = batch.last()
            && !dist.is_nan()
        {
            self.last_dist = dist;
        }
    }
}

/// Mode-H first batch: the `nprobe` nearest lists' exact-rescored
/// pool, which is all `off` returns. Under an iterative mode the
/// state for more batches stays in `state.cont` (unless nothing is
/// left); under `off` it lives for this call only (the query is moved
/// in, not copied, and only the first `nprobe` lists are kept).
///
/// `auto` returns `off`'s batch with the early stop and keeps a
/// [`Restart`]; one that drains it starts the `relaxed_order` scan in
/// [`super::next_iterative_batch`], unless the batch fetched every
/// record of every list.
pub(super) fn ivf_first_batch(
    state: &mut ScanState,
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: Vec<f32>,
    pred: Option<Predicate>,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let setting = iterative_scan();
    let mode = match setting {
        IterativeScan::Auto => IterativeScan::Off,
        explicit => explicit,
    };
    let prune = early_stop(setting, scan_prune());
    let mut cont =
        IvfCont::begin(index, meta, query, pred, mode, prune);
    let mut first = cont.next_batch(index, heap, cont.nprobe);
    if setting == IterativeScan::Auto {
        // Every record of every list fetched: a restart would
        // find only the rows returned.
        let whole = cont.next >= cont.n_lists
            && cont.kept_all
            && cont.rescored_upto == cont.cands.len();
        if !whole {
            // The candidates the batch fetched sit first in `cands`.
            cont.cands.truncate(cont.rescored_upto);
            state.restart = Some(Box::new(Restart {
                query: cont.query,
                pred,
                fetched: cont.cands,
            }));
        }
    } else if mode != IterativeScan::Off && !cont.exhausted() {
        cont.settle(&mut first);
        state.cont = Some(Box::new(cont));
    }
    first
}

/// The `relaxed_order` scan an `auto` scan goes on as once the
/// executor drained its first batch and wants more. It probes from
/// the nearest lists again (the first batch kept only its best
/// candidates), leaves out the candidates the batch fetched, and
/// counts them against `cubelet.max_scan_tuples`.
pub(super) fn restart_relaxed(
    index: Index,
    restart: Restart,
) -> IvfCont {
    let meta = metapage::read(index);
    let mut cont = IvfCont::begin(
        index,
        &meta,
        restart.query,
        restart.pred,
        IterativeScan::RelaxedOrder,
        false,
    );
    cont.rescored = restart.fetched.len() as u64;
    cont.past_first = true;
    cont.skip = restart.fetched.iter().map(|c| c.tid).collect();
    cont.skip.sort_unstable();
    cont
}

/// Removes the candidates whose TID is in `seen` (sorted).
fn drop_seen(
    cands: &mut Vec<Candidate>,
    seen: &[(u32, u16)],
) {
    if !seen.is_empty() {
        cands.retain(|c| seen.binary_search(&c.tid).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversion is reported once its check has run, once: not
    /// before, not again, and asked no more once answered.
    #[test]
    fn a_conversion_is_reported_once_checked_and_once() {
        let reported = AtomicBool::new(false);
        let asked = &std::cell::Cell::new(0);
        let checked = |answer| {
            move || {
                asked.set(asked.get() + 1);
                answer
            }
        };
        assert_eq!(
            conversion_to_report(&reported, checked(None)),
            None
        );
        let rejected = Some(Some("F16C"));
        assert_eq!(
            conversion_to_report(&reported, checked(rejected)),
            Some("F16C")
        );
        assert_eq!(
            conversion_to_report(&reported, checked(rejected)),
            None
        );
        assert_eq!(asked.get(), 2);
        let passed = AtomicBool::new(false);
        assert_eq!(
            conversion_to_report(&passed, checked(Some(None))),
            None
        );
        assert!(passed.load(Ordering::Relaxed));
    }

    /// One line a rejected path, naming it and what it serves; none
    /// on healthy hardware.
    #[test]
    fn rejected_paths_log_a_line_each() {
        assert!(rejection_lines(&[]).is_empty());
        assert_eq!(
            rejection_lines(&[
                ("scan", "AVX-512"),
                ("f16 conversion", "F16C"),
            ]),
            [
                "pg_cubelet: the AVX-512 scan path disagrees with \
                 the scalar one and is not used",
                "pg_cubelet: the F16C f16 conversion path disagrees \
                 with the scalar one and is not used",
            ]
        );
    }

    fn candidate(
        block: u32,
        offset: u16,
    ) -> Candidate {
        Candidate {
            tid: (block, offset),
            est: 0.0,
            lo: f32::NEG_INFINITY,
        }
    }

    fn tids(cands: &[Candidate]) -> Vec<(u32, u16)> {
        cands.iter().map(|c| c.tid).collect()
    }

    #[test]
    fn drop_seen_removes_exactly_the_tids_it_is_given() {
        let mut cands: Vec<Candidate> =
            [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)]
                .into_iter()
                .map(|(block, offset)| candidate(block, offset))
                .collect();
        drop_seen(&mut cands, &[(0, 2), (1, 1), (2, 2)]);
        assert_eq!(tids(&cands), [(0, 1), (1, 2), (2, 1)]);
    }

    #[test]
    fn drop_seen_with_nothing_seen_or_nothing_in_common_changes_nothing()
     {
        let mut cands = vec![candidate(3, 1), candidate(1, 7)];
        drop_seen(&mut cands, &[]);
        assert_eq!(tids(&cands), [(3, 1), (1, 7)]);
        drop_seen(&mut cands, &[(0, 1), (3, 2), (9, 9)]);
        assert_eq!(
            tids(&cands),
            [(3, 1), (1, 7)],
            "a block and an offset are both compared"
        );
    }

    #[test]
    fn drop_seen_can_empty_the_candidates() {
        let mut cands = vec![candidate(5, 5), candidate(6, 6)];
        drop_seen(&mut cands, &[(5, 5), (6, 6)]);
        assert!(cands.is_empty());
    }
}
