//! The IVF probe: scoring list pages by RaBitQ codes, the rescore,
//! and an iterative scan's continuation.

use pgrx::prelude::*;

use crate::gucs::IterativeScan;
use crate::engine::{
    blockscan::{
        self, CandBuf, Candidate, Plan, ScanCounters, Scoring,
        nan_last,
    },
    buffer::Index,
    chain::{Chain, Walker},
    cpu_paths::kernel_for_scan,
    heap::{Heap, tid_of},
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::{first_non_finite, key_to_distance},
    options::ASSUMED_TOP_K,
    scorer::Scorer,
};

use super::directory::{cached_directory, cached_rotation};
use super::filter::Predicate;
use super::last_scan::{
    record_lists_probed, record_scan_batch, record_scan_capped,
    record_scan_counters, record_scan_deepened,
};
use super::{iterative_scan, max_scan_tuples, scan_prune};
use super::plan::{self, Batch, For, early_stop};

/// The [`Scorer`] of `query` against `index`: errors on a
/// non-finite component; the rotation is the backend's cached one.
fn scorer(
    index: Index,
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
    let rotation = cached_rotation(index, meta);

    Scorer::build(
        meta.metric,
        meta.seed,
        kernel_for_scan(),
        &rotation,
        query,
    )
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
    // geometry.
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    walker.list_pages(
        head_block,
        &geometry,
        Chain::List,
        |_, list_page| {
            blockscan::scan_page(
                list_page, scoring, filter, buf, counters,
            );
        },
    );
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
    // (`heap::Fetch::exact_key`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let mut rescored = Vec::new();
    for tid in tids {
        // A batch is up to a pool of heap fetches, and an iterative
        // scan runs several per `amgettuple`: stay cancellable.
        check_for_interrupts();
        if let Some(key) = fetch.exact_key(
            tid,
            meta.heap_attnum,
            meta.metric,
            query,
            &mut scratch,
        ) {
            rescored.push((tid, key_to_distance(meta.metric, key)));
        }
    }
    drop(fetch);

    // `nan_last`: a NaN distance sorts last instead of aborting.
    rescored.sort_by(|a, b| nan_last(a.1, b.1));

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
    // One scratch for the whole rescore (`heap::Fetch::exact_key`).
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
            fetch.exact_key(
                tid_of(c.tid),
                meta.heap_attnum,
                meta.metric,
                query,
                &mut scratch,
            )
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

/// How an [`IvfCont`] keeps and serves its batches.
enum Order {
    /// `off`, and `auto`'s first batch: one bounded batch, keeping
    /// the best `pool` candidates by estimate while it scans.
    /// `prune`: it stops its rescore early ([`early_stop`]), `auto`
    /// only.
    Single { prune: bool },
    /// `relaxed_order`: every batch served as it is.
    Relaxed,
    /// `strict_order`: rows closer than `last`, the last distance
    /// handed out, are dropped from later batches.
    Strict { last: f32 },
}

impl Order {
    /// The scan keeps only the best `pool` candidates. An iterative
    /// one keeps them all, since it deepens past any pool, and
    /// rescores every batch whole: the early stop leaves out
    /// candidates a batch cannot serve in order, and a later batch
    /// would hand them out after farther rows.
    fn bounded(&self) -> bool {
        matches!(self, Order::Single { .. })
    }

    fn prunes(&self) -> bool {
        matches!(self, Order::Single { prune: true })
    }

    /// `strict_order`: drops the rows of a freshly sorted batch that
    /// are closer than the last distance handed out, then
    /// remembers this batch's last one (never a NaN). The other
    /// orders leave the batch as it is.
    fn settle(
        &mut self,
        batch: &mut Vec<(pg_sys::ItemPointerData, f32)>,
    ) {
        let Order::Strict { last } = self else {
            return;
        };
        let dropped =
            batch.partition_point(|r| nan_last(r.1, *last).is_lt());
        batch.drain(..dropped);

        if let Some(&(_, dist)) = batch.last()
            && !dist.is_nan()
        {
            *last = dist;
        }
    }
}

/// The ranked lists and how far the probe got.
struct Lists {
    /// `(list number, head block)` of the non-empty lists, nearest
    /// centroid first. Lists are disjoint, so a list probed once
    /// never comes back: no visited set, no duplicates.
    heads: Vec<(u32, pg_sys::BlockNumber)>,
    /// Position in `heads` of the next unprobed list.
    next: usize,
    /// The non-empty lists of the index, `heads.len()` but for
    /// `off`, which keeps only `nprobe`.
    total: usize,
}

impl Lists {
    fn new(
        heads: Vec<(u32, pg_sys::BlockNumber)>,
        total: usize,
    ) -> Self {
        debug_assert!(heads.len() <= total);

        Lists {
            heads,
            next: 0,
            total,
        }
    }

    /// The next `n` unprobed lists (fewer at the end), now probed.
    fn take(
        &mut self,
        n: usize,
    ) -> &[(u32, pg_sys::BlockNumber)] {
        let from = self.next;
        self.next = from.saturating_add(n).min(self.heads.len());

        &self.heads[from..self.next]
    }

    /// Every kept list probed.
    fn done(&self) -> bool {
        self.next >= self.heads.len()
    }

    fn probed(&self) -> usize {
        self.next
    }

    fn len(&self) -> usize {
        self.heads.len()
    }

    /// Every non-empty list of the index probed, not only every
    /// kept one.
    fn all_probed(&self) -> bool {
        self.next >= self.total
    }
}

/// The estimated candidates of the lists probed last.
struct Pending {
    /// `cands[..upto]` already rescored; the rest is partitioned
    /// slice by slice as needed.
    cands: Vec<Candidate>,
    upto: usize,
    /// The last probe kept every record it scanned (the bounded
    /// buffer dropped none).
    kept_all: bool,
}

impl Pending {
    fn new() -> Self {
        Pending {
            cands: Vec::new(),
            upto: 0,
            kept_all: true,
        }
    }

    /// Candidates not yet rescored.
    fn left(&self) -> usize {
        self.cands.len() - self.upto
    }

    fn is_drained(&self) -> bool {
        self.upto >= self.cands.len()
    }

    /// A fresh probe's candidates, replacing drained ones.
    fn refill(
        &mut self,
        cands: Vec<Candidate>,
        kept_all: bool,
    ) {
        debug_assert!(self.cands.is_empty() && self.upto == 0);
        self.cands = cands;
        self.kept_all = kept_all;
    }

    /// The next `take` (> 0) candidates by estimate, in no order.
    fn slice(
        &mut self,
        take: usize,
    ) -> &mut [Candidate] {
        debug_assert!(0 < take && take <= self.left());
        let from = self.upto;
        // Only the slice's membership matters (it is rescored and
        // re-sorted), so partition in O(n) rather than sort.
        // `nan_last`: a NaN estimate lands on the worse side
        // instead of panicking.
        if take < self.left() {
            self.cands[from..]
                .select_nth_unstable_by(take - 1, |a, b| {
                    nan_last(a.est, b.est)
                });
        }

        &mut self.cands[from..from + take]
    }

    /// Marks the slice's `fetched` (indices into it) rescored.
    fn rescored(
        &mut self,
        fetched: &[usize],
    ) {
        // The fetched candidates go to the front, in order: what is
        // left of the slice is what a deeper batch rescores first.
        let slice = &mut self.cands[self.upto..];
        // Ascending, or a swap would move a fetched one away.
        debug_assert!(fetched.windows(2).all(|w| w[0] < w[1]));
        for (to, &at) in fetched.iter().enumerate() {
            slice.swap(to, at);
        }
        self.upto += fetched.len();
    }

    /// Frees the candidates once all are rescored.
    fn release_drained(&mut self) {
        if self.is_drained() {
            self.cands = Vec::new();
            self.upto = 0;
        }
    }

    /// The candidates rescored so far.
    fn into_fetched(mut self) -> Vec<Candidate> {
        self.cands.truncate(self.upto);

        self.cands
    }
}

/// `cubelet.max_scan_tuples` and what is spent of it.
struct Budget {
    /// No batch starts once this many rows have been rescored, and
    /// a slice is cut to what is left.
    cap: u64,
    rescored: u64,
    /// A batch was served: every later slice is cut to what the cap
    /// leaves, even when the first batch rescored nothing.
    past_first: bool,
}

impl Budget {
    fn new(cap: u64) -> Self {
        Budget {
            cap,
            rescored: 0,
            past_first: false,
        }
    }

    /// Going on past `fetched` rows another scan rescored.
    fn resumed(
        self,
        fetched: u64,
    ) -> Self {
        Budget {
            rescored: fetched,
            past_first: true,
            ..self
        }
    }

    /// `take` cut to what the cap leaves; the first batch is never
    /// cut.
    fn cut(
        &mut self,
        take: usize,
    ) -> usize {
        let take = if self.past_first {
            take.min(self.cap.saturating_sub(self.rescored) as usize)
        } else {
            take
        };
        self.past_first = true;

        take
    }

    fn spend(
        &mut self,
        n: u64,
    ) {
        self.rescored += n;
    }

    fn spent(&self) -> bool {
        self.rescored >= self.cap
    }
}

/// What an iterative mode-H scan carries between `amgettuple` calls:
/// the lists ranked once on the first call, the position of the next
/// unprobed one, the probed lists' candidates not yet rescored, and
/// everything a batch needs. All OWNED: no buffer stays pinned
/// (`scan_list` releases per page).
pub(super) struct IvfCont {
    meta: MetaPage,
    query: Vec<f32>,
    scorer: Scorer,
    lists: Lists,
    /// Lists in the first batch ([`plan::batch`]); a continuation
    /// batch probes as many again.
    nprobe: usize,
    pred: Option<Predicate>,
    /// Rows exact-rescored per batch ([`plan::batch`]).
    pool: usize,
    pending: Pending,
    budget: Budget,
    order: Order,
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
        // per candidate or per list. The rotation's own tables are
        // the backend's cached ones.
        let scorer = scorer(index, meta, &query);

        let directory = cached_directory(index, meta);

        // `n_lists` is about `sqrt(rows)`.
        let ranked_lists = directory.ranked(meta.metric, &query);

        let Batch { pool, nprobe } = plan::batch(
            meta,
            pred.is_some(),
            For::Scan {
                n_lists: directory.n_entries(),
                iterative: mode != IterativeScan::Off,
            },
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
        let order = match mode {
            IterativeScan::StrictOrder => Order::Strict {
                last: f32::NEG_INFINITY,
            },
            IterativeScan::Off => Order::Single { prune },
            _ => Order::Relaxed,
        };

        IvfCont {
            meta: *meta,
            query,
            scorer,
            lists: Lists::new(heads, ranked_lists.len()),
            nprobe,
            pred,
            pool,
            pending: Pending::new(),
            budget: Budget::new(max_scan_tuples()),
            order,
            skip: Vec::new(),
        }
    }

    /// Probes the next `n_lists` lists (RaBitQ-estimated candidates,
    /// with the optional in-loop filter intersection) into
    /// `pending`. The directory is fetched from the cache here (a
    /// later `amgettuple` may find it evicted and read again): each
    /// list's prep needs its centroid and the cached `P^T c`.
    fn probe(
        &mut self,
        index: Index,
        n_lists: usize,
    ) {
        let directory = cached_directory(index, &self.meta);
        let mut buf = if self.order.bounded() {
            CandBuf::best(self.pool)
        } else {
            CandBuf::unbounded()
        };
        let mut counters = ScanCounters::default();
        let filter = self.pred.map(|p| (p.lo, p.hi));
        let lists = self.lists.take(n_lists);
        for &(list, head) in lists {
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
            let scoring = self.scorer.scoring(self.order.prunes());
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
        let probed = lists.len();
        let mut cands = buf.into_candidates();
        let kept_all = cands.len() as u64 == counters.scanned;
        drop_seen(&mut cands, &self.skip);
        self.pending.refill(cands, kept_all);
        record_scan_counters(&counters);
        record_lists_probed(probed);
    }

    /// Every candidate rescored and every list probed.
    fn exhausted(&self) -> bool {
        self.pending.is_drained() && self.lists.done()
    }

    /// The next batch, exact-rescored, best first (settled by
    /// [`Order::settle`]): the next `pool` candidates of the probed
    /// lists by estimated distance (deepen), or once none are left
    /// the best `pool` of the next `n_lists` lists (widen).
    fn next_batch(
        &mut self,
        index: Index,
        heap: Heap,
        n_lists: usize,
    ) -> Vec<(pg_sys::ItemPointerData, f32)> {
        if self.pending.is_drained() {
            self.probe(index, n_lists);
        } else {
            record_scan_deepened();
        }

        let take =
            self.budget.cut(self.pending.left().min(self.pool));
        // `auto`'s first batch stops its rescore early (module
        // docs of `blockscan`); `off` and an
        // iterative scan rescore every slice whole.
        let prune = self.order.prunes();
        // An empty probe step (a pushed key rejected every
        // record) opens no heap fetch.
        let mut rows = if take == 0 {
            record_scan_batch(0);
            Vec::new()
        } else {
            let slice = self.pending.slice(take);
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
            self.pending.rescored(&outcome.fetched);
            self.budget.spend(outcome.fetched.len() as u64);
            record_scan_batch(outcome.fetched.len() as u64);
            rows
        };
        // A bounded (`off`) batch is the first and only one, and
        // an `auto` scan carries the candidates it
        // fetched over to its restart.
        if !self.order.bounded() {
            self.pending.release_drained();
        }
        self.order.settle(&mut rows);

        rows
    }

    /// The next iterative batch, `None` when over (everything
    /// rescored and probed, or `cubelet.max_scan_tuples` reached).
    fn next(
        &mut self,
        index: Index,
        heap: Heap,
    ) -> Option<Vec<(pg_sys::ItemPointerData, f32)>> {
        if self.exhausted() {
            return None;
        }
        let left = self.pending.left();
        if self.budget.spent() {
            record_scan_capped();
            pgrx::debug1!(
                "pg_cubelet: iterative scan stopped by \
                 cubelet.max_scan_tuples ({}): {} rows rescored, \
                 {left} candidates and {} of {} lists unprobed",
                self.budget.cap,
                self.budget.rescored,
                self.lists.len() - self.lists.probed(),
                self.lists.len()
            );

            return None;
        }
        check_for_interrupts();
        let step = self.nprobe.max(1);
        let batch = self.next_batch(index, heap, step);
        pgrx::debug1!(
            "pg_cubelet: iterative scan batch: {} rows, {} rescored \
             so far, {left} candidates were left, {} of {} lists \
             probed",
            batch.len(),
            self.budget.rescored,
            self.lists.probed(),
            self.lists.len()
        );

        Some(batch)
    }

    /// `auto` after its first batch: the [`Restart`], or `None` when
    /// the batch fetched every record of every list (a restart
    /// would find only the rows returned).
    fn into_restart(self) -> Option<Restart> {
        debug_assert!(
            self.order.bounded(),
            "only a bounded batch keeps its fetched candidates"
        );
        let whole = self.lists.all_probed()
            && self.pending.kept_all
            && self.pending.is_drained();

        (!whole).then(|| Restart {
            query: self.query,
            pred: self.pred,
            fetched: self.pending.into_fetched(),
        })
    }
}

/// What an `auto` scan keeps after its first batch: the query and
/// pushed key to restart from, and the candidates the batch fetched,
/// found or not (the restart leaves them out; they count against
/// `cubelet.max_scan_tuples`).
pub(super) struct Restart {
    query: Vec<f32>,
    pred: Option<Predicate>,
    fetched: Vec<Candidate>,
}

impl Restart {
    /// The `relaxed_order` scan an `auto` scan goes on as once the
    /// executor drained its first batch and wants more. It probes
    /// from the nearest lists again: the first batch kept only its
    /// best candidates.
    fn resume(
        self,
        index: Index,
    ) -> IvfCont {
        let meta = metapage::read(index);
        let cont = IvfCont::begin(
            index,
            &meta,
            self.query,
            self.pred,
            IterativeScan::RelaxedOrder,
            false,
        );
        let mut skip: Vec<(u32, u16)> =
            self.fetched.iter().map(|c| c.tid).collect();
        skip.sort_unstable();

        IvfCont {
            budget: cont.budget.resumed(self.fetched.len() as u64),
            skip,
            ..cont
        }
    }
}

/// What an iterative mode-H scan goes on with after a batch.
/// Boxed: an `IvfCont` dwarfs the rest of the scan state.
pub(super) enum More {
    /// `auto`: start `relaxed_order` if the executor asks for more.
    Restart(Box<Restart>),
    Cont(Box<IvfCont>),
}

impl More {
    /// The next iterative batch and what goes on after it, `None`
    /// when over ([`IvfCont::next`]). A [`Restart`] resumes first.
    pub(super) fn next(
        self,
        index: Index,
        heap: Heap,
    ) -> Option<(Vec<(pg_sys::ItemPointerData, f32)>, More)> {
        let mut cont = match self {
            More::Restart(restart) => Box::new(restart.resume(index)),
            More::Cont(cont) => cont,
        };
        let batch = cont.next(index, heap)?;

        Some((batch, More::Cont(cont)))
    }
}

/// Mode-H first batch: the `nprobe` nearest lists' exact-rescored
/// pool, which is all `off` returns. Under an iterative mode the
/// state for more batches comes back as [`More`] (unless nothing is
/// left); under `off` it lives for this call only (the query is moved
/// in, not copied, and only the first `nprobe` lists are kept).
///
/// `auto` returns `off`'s batch with the early stop and keeps a
/// [`Restart`]; one that drains it starts the `relaxed_order` scan in
/// [`More::next`], unless the batch fetched every record of every
/// list.
pub(super) fn ivf_first_batch(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: Vec<f32>,
    pred: Option<Predicate>,
) -> (Vec<(pg_sys::ItemPointerData, f32)>, Option<More>) {
    let setting = iterative_scan();
    let mode = match setting {
        IterativeScan::Auto => IterativeScan::Off,
        explicit => explicit,
    };
    let prune = early_stop(setting, scan_prune());
    let mut cont =
        IvfCont::begin(index, meta, query, pred, mode, prune);
    let first = cont.next_batch(index, heap, cont.nprobe);
    let more = if setting == IterativeScan::Auto {
        cont.into_restart().map(|r| More::Restart(Box::new(r)))
    } else if mode != IterativeScan::Off && !cont.exhausted() {
        Some(More::Cont(Box::new(cont)))
    } else {
        None
    };

    (first, more)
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

    #[test]
    fn the_first_cut_is_whole_and_later_ones_stop_at_the_cap() {
        let mut budget = Budget::new(10);
        assert_eq!(budget.cut(25), 25, "the first batch is whole");
        budget.spend(25);
        assert!(budget.spent());
        assert_eq!(budget.cut(5), 0);

        let mut budget = Budget::new(10);
        assert_eq!(budget.cut(0), 0);
        assert_eq!(
            budget.cut(25),
            10,
            "an empty first batch still counts as served"
        );
        budget.spend(4);
        assert!(!budget.spent());
        assert_eq!(budget.cut(25), 6);
        assert_eq!(budget.cut(3), 3);
    }

    #[test]
    fn a_resumed_budget_counts_the_fetched_and_cuts_at_once() {
        let mut budget = Budget::new(10).resumed(7);
        assert!(!budget.spent());
        assert_eq!(budget.cut(25), 3);
        budget.spend(3);
        assert!(budget.spent());
        assert!(Budget::new(10).resumed(10).spent());
    }

    fn rows(dists: &[f32]) -> Vec<(pg_sys::ItemPointerData, f32)> {
        dists
            .iter()
            .map(|&d| (pg_sys::ItemPointerData::default(), d))
            .collect()
    }

    fn last(order: &Order) -> f32 {
        match order {
            Order::Strict { last } => *last,
            _ => unreachable!("strict only"),
        }
    }

    #[test]
    fn strict_drops_rows_closer_than_the_last_one_handed_out() {
        let mut order = Order::Strict {
            last: f32::NEG_INFINITY,
        };
        let mut batch = rows(&[1.0, 2.0, 3.0]);
        order.settle(&mut batch);
        assert_eq!(batch.len(), 3, "nothing handed out yet");
        assert_eq!(last(&order), 3.0);

        let mut batch = rows(&[2.0, 3.0, 5.0, f32::NAN]);
        order.settle(&mut batch);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].1, 3.0, "a tie with the last one stays");
        assert_eq!(last(&order), 3.0, "a NaN is never remembered");

        let mut batch = rows(&[1.0]);
        order.settle(&mut batch);
        assert!(batch.is_empty());
        assert_eq!(last(&order), 3.0, "an empty batch keeps it");
    }

    #[test]
    fn relaxed_and_single_serve_every_batch_as_it_is() {
        for mut order in [
            Order::Relaxed,
            Order::Single { prune: false },
            Order::Single { prune: true },
        ] {
            let mut batch = rows(&[1.0, 5.0]);
            order.settle(&mut batch);
            let mut batch = rows(&[2.0, 3.0]);
            order.settle(&mut batch);
            assert_eq!(batch.len(), 2);
        }
    }

    fn pending(ests: &[f32]) -> Pending {
        let mut pending = Pending::new();
        let cands = ests
            .iter()
            .enumerate()
            .map(|(i, &est)| Candidate {
                est,
                ..candidate(0, i as u16)
            })
            .collect();
        pending.refill(cands, true);

        pending
    }

    fn offsets(cands: &[Candidate]) -> Vec<u16> {
        cands.iter().map(|c| c.tid.1).collect()
    }

    #[test]
    fn a_slice_is_the_best_estimates_left_and_a_nan_is_the_worst() {
        let mut pending = pending(&[5.0, f32::NAN, 1.0, 4.0, 2.0]);
        let mut best = offsets(pending.slice(2));
        best.sort_unstable();
        assert_eq!(best, [2, 4]);
        pending.rescored(&[0, 1]);
        assert_eq!(pending.left(), 3);

        let mut next = offsets(pending.slice(2));
        next.sort_unstable();
        assert_eq!(next, [0, 3], "the NaN goes last");
        pending.rescored(&[0, 1]);
        assert_eq!(offsets(pending.slice(1)), [1]);
    }

    #[test]
    fn the_fetched_go_first_and_the_rest_is_rescored_next() {
        let mut pending = pending(&[1.0, 2.0, 3.0, 9.0]);
        let slice = offsets(pending.slice(3));
        // The early stop fetched the slice's second and third.
        pending.rescored(&[1, 2]);
        assert!(!pending.is_drained());
        assert_eq!(pending.left(), 2);
        pending.release_drained();
        assert_eq!(pending.left(), 2, "not drained: kept");
        let mut left = offsets(pending.slice(2));
        left.sort_unstable();
        assert_eq!(left, [slice[0], 3]);
        assert_eq!(
            offsets(&pending.into_fetched()),
            [slice[1], slice[2]]
        );
    }

    #[test]
    fn drained_candidates_are_released_for_the_next_probe() {
        let mut pending = pending(&[1.0, 2.0]);
        pending.slice(2);
        pending.rescored(&[0, 1]);
        assert!(pending.is_drained());
        pending.release_drained();
        assert_eq!(pending.left(), 0);
        // `refill` asserts it starts empty.
        pending.refill(vec![candidate(1, 1)], false);
        assert_eq!(pending.left(), 1);
        assert!(!pending.kept_all);
    }

    #[test]
    fn lists_take_stops_at_the_end_and_all_probed_needs_the_total() {
        let mut lists =
            Lists::new(vec![(0, 10), (1, 11), (2, 12)], 5);
        assert_eq!(lists.take(2), [(0, 10), (1, 11)]);
        assert!(!lists.done());
        assert_eq!(lists.take(usize::MAX), [(2, 12)]);
        assert!(lists.done());
        assert!(lists.take(1).is_empty());
        assert_eq!((lists.probed(), lists.len()), (3, 3));
        assert!(!lists.all_probed(), "`off` kept 3 of 5 lists");

        let mut lists = Lists::new(vec![(4, 40)], 1);
        lists.take(1);
        assert!(lists.all_probed());
    }
}
