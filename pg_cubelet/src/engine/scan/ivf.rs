//! The IVF probe: scoring list pages by RaBitQ codes, the rescore,
//! and an iterative scan's continuation.

use std::rc::Rc;

use pgrx::prelude::*;

use crate::gucs::IterativeScan;
use crate::engine::{
    blockscan::{
        self, CandBuf, Candidate, Plan, ScanCounters, Scoring,
        nan_last,
    },
    buffer::Index,
    cache::Directory,
    chain::{ChainRef, Walker},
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

mod progress;
use self::progress::{Budget, Lists, Order, Pending, Seen};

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

/// Walks one list's chain from its head (its pages must carry the
/// chain id, [`Walker::chain_pages`]), handing each page to
/// [`blockscan::scan_page`] to score against the prepared list.
///
/// `filter` is mode H's pushed key range: a record whose filter value
/// is NULL or outside it is skipped before scoring (a block with no
/// passing record is not scored). `None` never reads the filter
/// arrays.
fn scan_list(
    index: Index,
    chain: ChainRef,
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
    walker.chain_pages(chain, &geometry, |_, page| {
        blockscan::scan_page(page, scoring, filter, buf, counters);
    });
}

/// Rescores `tids` exactly from the heap (an invisible tuple drops
/// out), sorted by distance.
pub(super) fn rescore_and_sort(
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    tids: &[pg_sys::ItemPointerData],
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let mut fetch = heap.fetch();
    let ahead = heap.read_ahead();
    let mut coming = tids.iter().skip(1);
    for &tid in coming.by_ref().take(ahead.window()) {
        ahead.prefetch(tid);
    }
    // One scratch for the whole rescore: a fetch allocates nothing
    // (`heap::Fetch::exact_key`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let mut rescored = Vec::new();
    for &tid in tids {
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
        if ahead.window() > 0
            && let Some(&tid) = coming.next()
        {
            ahead.prefetch(tid);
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
    let ahead = heap.read_ahead();
    // One scratch for the whole rescore (`heap::Fetch::exact_key`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let outcome = blockscan::rescore_progressive(
        cands,
        plan,
        prune,
        ahead.window(),
        &mut |c| ahead.prefetch(tid_of(c.tid)),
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

/// Cuts `found` to the best `pool` by estimate, in no order, and
/// returns the worst of them: a further candidate must be below it.
fn keep_best(
    found: &mut Vec<(Candidate, usize)>,
    pool: usize,
) -> f32 {
    if found.len() < pool {
        return f32::INFINITY;
    }
    let (_, &mut (worst, _), _) = found
        .select_nth_unstable_by(pool - 1, |a, b| {
            nan_last(a.0.est, b.0.est)
        });
    found.truncate(pool);

    // As `CandBuf::trim_if_full`: a NaN bounds nothing.
    if worst.est.is_nan() {
        f32::INFINITY
    } else {
        worst.est
    }
}

/// The live rows nearest `query`, best first, each with its exact
/// key and its list: the best `pool` candidates of `lists`
/// ([`Directory::ranked_first`]), rescored (`engine::shadow`,
/// `engine::recalibrate`). No session setting applies, and
/// `cubelet.last_scan_stats()` keeps the last scan's.
pub(crate) fn nearest(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    directory: &Directory,
    query: &[f32],
    lists: &[(usize, f32)],
    pool: usize,
) -> Vec<(f32, (u32, u16), usize)> {
    let mut scorer = scorer(index, meta, query);
    let mut counters = ScanCounters::default();
    let mut found: Vec<(Candidate, usize)> = Vec::new();
    let mut below = f32::INFINITY;
    let pool = pool.max(1);
    for &(entry, _) in lists {
        check_for_interrupts();
        scorer.prepare(
            entry as u32,
            directory.centroid(entry),
            &directory.rotated(entry),
        );
        let mut buf = CandBuf::best_below(pool, below);
        scan_list(
            index,
            directory.chain(entry),
            meta,
            &scorer.scoring(false),
            None,
            &mut buf,
            &mut counters,
        );
        found.extend(
            buf.into_candidates().into_iter().map(|c| (c, entry)),
        );
        // Not every probed list's: there can be very many.
        if found.len() >= 2 * pool {
            below = keep_best(&mut found, pool);
        }
    }
    keep_best(&mut found, pool);

    let mut fetch = heap.fetch();
    let mut scratch = vec![0f32; meta.dim as usize];
    let mut rows: Vec<(f32, (u32, u16), usize)> = found
        .into_iter()
        .filter_map(|(c, list)| {
            check_for_interrupts();
            let key = fetch.exact_key(
                tid_of(c.tid),
                meta.heap_attnum,
                meta.metric,
                query,
                &mut scratch,
            )?;

            Some((key, c.tid, list))
        })
        .collect();
    rows.sort_by(|a, b| nan_last(a.0, b.0).then(a.1.cmp(&b.1)));

    rows
}

/// What an iterative mode-H scan carries between `amgettuple` calls:
/// the lists ranked once on the first call, the position of the next
/// unprobed one, the probed lists' candidates not yet rescored, and
/// everything a batch needs. All OWNED: no buffer stays pinned
/// (`scan_list` releases per page).
struct IvfCont {
    meta: MetaPage,
    /// The directory the lists were ranked in, kept for the scan: a
    /// split or a rewrite (`engine::split`) may publish another
    /// meanwhile, whose entries mean other lists.
    directory: Rc<Directory>,
    query: Vec<f32>,
    scorer: Scorer,
    lists: Lists,
    /// Lists a batch probes ([`plan::batch`]): at least one for an
    /// iterative scan, whose later batches probe as many again.
    nprobe: usize,
    pred: Option<Predicate>,
    /// Rows exact-rescored per batch ([`plan::batch`]).
    pool: usize,
    pending: Pending,
    budget: Budget,
    order: Order,
    skip: Seen,
}

impl IvfCont {
    /// Mode-H IVF probe setup (`scan` module docs have the design):
    /// rotates the query and ranks the lists, ready for
    /// [`IvfCont::next_batch`].
    fn begin(
        index: Index,
        meta: &MetaPage,
        query: Vec<f32>,
        pred: Option<Predicate>,
        order: Order,
    ) -> Self {
        // The query's rotation (`P^T q`), the kernel and the prep
        // buffers: once per scan — never recomputed
        // per candidate or per list. The rotation's own tables are
        // the backend's cached ones.
        let scorer = scorer(index, meta, &query);

        let directory = cached_directory(index, meta);

        let Batch {
            pool,
            nprobe,
            ranking,
        } = plan::batch(
            meta,
            pred.is_some(),
            For::Scan {
                n_lists: directory.n_entries(),
                iterative: order.iterative(),
            },
        );
        debug_assert!(!order.iterative() || nprobe > 0);
        // `off` never probes past the first `nprobe` lists.
        let keep = if order.bounded() {
            nprobe
        } else {
            usize::MAX
        };
        let ranked = directory
            .ranked_first(ranking, meta.metric, &query, keep)
            .into_iter()
            .map(|(i, _)| (i as u32, directory.list_head(i)));
        let lists = Lists::new(ranked, directory.n_live());

        IvfCont {
            meta: *meta,
            directory,
            query,
            scorer,
            lists,
            nprobe,
            pred,
            pool,
            pending: Pending::new(),
            budget: Budget::new(max_scan_tuples()),
            order,
            skip: Seen::default(),
        }
    }

    /// Probes the next `nprobe` lists (RaBitQ-estimated candidates,
    /// with the optional in-loop filter intersection) into
    /// `pending`. Each list's prep needs its centroid and the
    /// directory's `P^T c`.
    fn probe(
        &mut self,
        index: Index,
    ) {
        let directory = &self.directory;
        let mut buf = if self.order.bounded() {
            CandBuf::best(self.pool)
        } else {
            CandBuf::unbounded()
        };
        let mut counters = ScanCounters::default();
        let filter = self.pred.map(|p| (p.lo, p.hi));
        let lists = self.lists.take(self.nprobe);
        for &(list, head) in lists {
            debug_assert_ne!(
                head, INVALID_BLOCK,
                "empty lists filtered before ranking"
            );
            let entry = list as usize;
            self.scorer.prepare(
                list,
                directory.centroid(entry),
                &directory.rotated(entry),
            );
            let scoring = self.scorer.scoring(self.order.prunes());
            scan_list(
                index,
                directory.chain(entry),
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
        self.skip.remove_from(&mut cands);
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
    /// the best `pool` of the next `nprobe` lists (widen).
    fn next_batch(
        &mut self,
        index: Index,
        heap: Heap,
    ) -> Vec<(pg_sys::ItemPointerData, f32)> {
        if self.pending.is_drained() {
            self.probe(index);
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
                self.budget.cap(),
                self.budget.rescored(),
                self.lists.len() - self.lists.probed(),
                self.lists.len()
            );

            return None;
        }
        check_for_interrupts();
        let batch = self.next_batch(index, heap);
        pgrx::debug1!(
            "pg_cubelet: iterative scan batch: {} rows, {} rescored \
             so far, {left} candidates were left, {} of {} lists \
             probed",
            batch.len(),
            self.budget.rescored(),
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
            && self.pending.kept_all()
            && self.pending.is_drained();

        (!whole).then(|| Restart {
            fetched: Seen::new(
                self.pending
                    .fetched()
                    .iter()
                    .map(|c| c.tid)
                    .collect(),
            ),
            query: self.query,
            pred: self.pred,
        })
    }
}

/// What an `auto` scan keeps after its first batch: the query and
/// pushed key to restart from, and the TIDs of the candidates the
/// batch fetched, found or not (the restart leaves them out; they
/// count against `cubelet.max_scan_tuples`).
struct Restart {
    query: Vec<f32>,
    pred: Option<Predicate>,
    fetched: Seen,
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
            Order::relaxed(),
        );

        IvfCont {
            budget: cont.budget.resumed(self.fetched.len() as u64),
            skip: self.fetched,
            ..cont
        }
    }
}

/// What an iterative mode-H scan goes on with after a batch.
pub(super) struct More(Next);

enum Next {
    /// `auto`: start `relaxed_order` if the executor asks for more.
    Restart(Restart),
    /// Boxed: an `IvfCont` dwarfs the rest of the scan state.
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
        let mut cont = match self.0 {
            Next::Restart(restart) => Box::new(restart.resume(index)),
            Next::Cont(cont) => cont,
        };
        let batch = cont.next(index, heap)?;

        Some((batch, More(Next::Cont(cont))))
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
///
/// `ordered`: the query is not NULL. Of one that is, `strict_order`
/// has no order to keep, so it drops no row.
pub(super) fn ivf_first_batch(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: Vec<f32>,
    pred: Option<Predicate>,
    ordered: bool,
) -> (Vec<(pg_sys::ItemPointerData, f32)>, Option<More>) {
    let setting = iterative_scan();
    let order = match setting {
        IterativeScan::Auto | IterativeScan::Off => {
            Order::single(early_stop(setting, scan_prune()))
        }
        IterativeScan::StrictOrder if ordered => Order::strict(),
        IterativeScan::RelaxedOrder | IterativeScan::StrictOrder => {
            Order::relaxed()
        }
    };
    let mut cont = IvfCont::begin(index, meta, query, pred, order);
    let first = cont.next_batch(index, heap);
    let more = if setting == IterativeScan::Auto {
        cont.into_restart().map(Next::Restart)
    } else if cont.order.iterative() && !cont.exhausted() {
        Some(Next::Cont(Box::new(cont)))
    } else {
        None
    };

    (first, more.map(More))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As a sort by estimate would cut them, and no bound while the
    /// pool is not full or a NaN is its worst.
    #[test]
    fn the_best_of_the_lists_are_kept() {
        let of = |ests: &[f32]| -> Vec<(Candidate, usize)> {
            ests.iter()
                .enumerate()
                .map(|(i, &est)| {
                    let tid = (i as u32, 1);
                    (Candidate { tid, est, lo: 0.0 }, i)
                })
                .collect()
        };
        let mut found = of(&[5.0, 1.0, f32::NAN, 3.0, 2.0, 4.0]);
        assert_eq!(keep_best(&mut found, 3), 3.0);
        let mut lists: Vec<usize> =
            found.iter().map(|f| f.1).collect();
        lists.sort_unstable();
        assert_eq!(lists, [1, 3, 4]);

        let mut few = of(&[1.0, 2.0]);
        assert_eq!(keep_best(&mut few, 3), f32::INFINITY);
        assert_eq!(few.len(), 2);
        let mut nan = of(&[1.0, f32::NAN]);
        assert_eq!(keep_best(&mut nan, 2), f32::INFINITY);
    }
}
