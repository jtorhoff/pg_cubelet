//! The parts of an [`IvfCont`](super::IvfCont)'s state. Their fields
//! are private to this module, so each part keeps its own
//! invariants.

use pgrx::pg_sys;

use crate::engine::blockscan::{Candidate, nan_last};

/// `(list number, head block)`.
type Head = (u32, pg_sys::BlockNumber);

/// How a scan keeps and serves its batches.
pub(super) struct Order(Kind);

enum Kind {
    /// `off`, and `auto`'s first batch: one bounded batch, keeping
    /// the best `pool` candidates by estimate while it scans.
    /// `prune`: it stops its rescore early
    /// ([`early_stop`](crate::engine::scan::plan::early_stop)).
    Single { prune: bool },
    /// `relaxed_order`: every batch served as it is.
    Relaxed,
    /// `strict_order`: rows closer than `last`, the last distance
    /// handed out that is not a NaN, are dropped from later batches.
    Strict { last: f32 },
}

impl Order {
    pub(super) fn single(prune: bool) -> Self {
        Order(Kind::Single { prune })
    }

    pub(super) fn relaxed() -> Self {
        Order(Kind::Relaxed)
    }

    pub(super) fn strict() -> Self {
        Order(Kind::Strict {
            last: f32::NEG_INFINITY,
        })
    }

    /// The scan keeps only the best `pool` candidates. An iterative
    /// one keeps them all, since it deepens past any pool, and
    /// rescores every batch whole: the early stop leaves out
    /// candidates a batch cannot serve in order, and a later batch
    /// would hand them out after farther rows.
    pub(super) fn bounded(&self) -> bool {
        matches!(self.0, Kind::Single { .. })
    }

    /// `relaxed_order` or `strict_order`: more batches can follow.
    pub(super) fn iterative(&self) -> bool {
        !self.bounded()
    }

    pub(super) fn prunes(&self) -> bool {
        matches!(self.0, Kind::Single { prune: true })
    }

    /// `strict_order`: drops the rows of a freshly sorted batch that
    /// are closer than the last non-NaN distance handed out, then
    /// remembers this batch's (NaNs sort last). The other orders
    /// leave the batch as it is.
    pub(super) fn settle(
        &mut self,
        batch: &mut Vec<(pg_sys::ItemPointerData, f32)>,
    ) {
        let Kind::Strict { last } = &mut self.0 else {
            return;
        };
        let dropped =
            batch.partition_point(|r| nan_last(r.1, *last).is_lt());
        batch.drain(..dropped);

        if let Some(&(_, dist)) =
            batch.iter().rfind(|r| !r.1.is_nan())
        {
            *last = dist;
        }
    }
}

/// The ranked lists and how far the probe got.
pub(super) struct Lists {
    /// `(list number, head block)` of the non-empty lists, nearest
    /// centroid first. Lists are disjoint, so a list probed once
    /// never comes back: no visited set, no duplicates.
    heads: Vec<Head>,
    /// Position in `heads` of the next unprobed list.
    next: usize,
    /// The non-empty lists of the index, `heads.len()` but for
    /// `off`, which keeps only `nprobe`.
    total: usize,
}

impl Lists {
    /// The first `keep` of the `ranked` lists.
    pub(super) fn new(
        ranked: impl ExactSizeIterator<Item = Head>,
        keep: usize,
    ) -> Self {
        let total = ranked.len();

        Lists {
            heads: ranked.take(keep).collect(),
            next: 0,
            total,
        }
    }

    /// The next `n` unprobed lists (fewer at the end), now probed.
    pub(super) fn take(
        &mut self,
        n: usize,
    ) -> &[Head] {
        let from = self.next;
        self.next = from.saturating_add(n).min(self.heads.len());

        &self.heads[from..self.next]
    }

    /// Every kept list probed.
    pub(super) fn done(&self) -> bool {
        self.next >= self.heads.len()
    }

    pub(super) fn probed(&self) -> usize {
        self.next
    }

    pub(super) fn len(&self) -> usize {
        self.heads.len()
    }

    /// Every non-empty list of the index probed, not only every
    /// kept one.
    pub(super) fn all_probed(&self) -> bool {
        self.next >= self.total
    }
}

/// The estimated candidates of the lists probed last.
pub(super) struct Pending {
    /// `cands[..upto]` already rescored; the rest is partitioned
    /// slice by slice as needed.
    cands: Vec<Candidate>,
    upto: usize,
    /// The last probe kept every record it scanned (the bounded
    /// buffer dropped none).
    kept_all: bool,
}

impl Pending {
    pub(super) fn new() -> Self {
        Pending {
            cands: Vec::new(),
            upto: 0,
            kept_all: true,
        }
    }

    /// Candidates not yet rescored.
    pub(super) fn left(&self) -> usize {
        self.cands.len() - self.upto
    }

    pub(super) fn is_drained(&self) -> bool {
        self.upto >= self.cands.len()
    }

    pub(super) fn kept_all(&self) -> bool {
        self.kept_all
    }

    /// A fresh probe's candidates, replacing drained ones.
    pub(super) fn refill(
        &mut self,
        cands: Vec<Candidate>,
        kept_all: bool,
    ) {
        debug_assert!(self.cands.is_empty() && self.upto == 0);
        self.cands = cands;
        self.kept_all = kept_all;
    }

    /// The next `take` (> 0) candidates by estimate, in no order.
    pub(super) fn slice(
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
    pub(super) fn rescored(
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
    pub(super) fn release_drained(&mut self) {
        if self.is_drained() {
            self.cands = Vec::new();
            self.upto = 0;
        }
    }

    /// The candidates rescored so far.
    pub(super) fn fetched(&self) -> &[Candidate] {
        &self.cands[..self.upto]
    }
}

/// `cubelet.max_scan_tuples` and what is spent of it.
pub(super) struct Budget {
    /// No batch starts once this many rows have been rescored, and
    /// a slice is cut to what is left.
    cap: u64,
    rescored: u64,
    /// A batch was served: every later slice is cut to what the cap
    /// leaves, even when the first batch rescored nothing.
    past_first: bool,
}

impl Budget {
    pub(super) fn new(cap: u64) -> Self {
        Budget {
            cap,
            rescored: 0,
            past_first: false,
        }
    }

    /// Going on past `fetched` rows another scan rescored.
    pub(super) fn resumed(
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
    pub(super) fn cut(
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

    pub(super) fn spend(
        &mut self,
        n: u64,
    ) {
        self.rescored += n;
    }

    pub(super) fn spent(&self) -> bool {
        self.rescored >= self.cap
    }

    pub(super) fn cap(&self) -> u64 {
        self.cap
    }

    pub(super) fn rescored(&self) -> u64 {
        self.rescored
    }
}

/// Heap TIDs a scan leaves out, sorted: the candidates an `auto`
/// scan's first batch fetched. Empty for every other scan.
#[derive(Default)]
pub(super) struct Seen(Vec<(u32, u16)>);

impl Seen {
    pub(super) fn new(mut tids: Vec<(u32, u16)>) -> Self {
        tids.sort_unstable();

        Seen(tids)
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    /// Removes the candidates it holds from `cands`.
    pub(super) fn remove_from(
        &self,
        cands: &mut Vec<Candidate>,
    ) {
        if !self.0.is_empty() {
            cands.retain(|c| self.0.binary_search(&c.tid).is_err());
        }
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
    fn seen_removes_exactly_the_tids_it_holds() {
        let mut cands: Vec<Candidate> =
            [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)]
                .into_iter()
                .map(|(block, offset)| candidate(block, offset))
                .collect();
        Seen::new(vec![(2, 2), (0, 2), (1, 1)])
            .remove_from(&mut cands);
        assert_eq!(tids(&cands), [(0, 1), (1, 2), (2, 1)]);
    }

    #[test]
    fn seen_with_nothing_or_nothing_in_common_removes_nothing() {
        let mut cands = vec![candidate(3, 1), candidate(1, 7)];
        Seen::default().remove_from(&mut cands);
        assert_eq!(tids(&cands), [(3, 1), (1, 7)]);
        Seen::new(vec![(9, 9), (0, 1), (3, 2)])
            .remove_from(&mut cands);
        assert_eq!(
            tids(&cands),
            [(3, 1), (1, 7)],
            "a block and an offset are both compared"
        );
    }

    #[test]
    fn seen_can_empty_the_candidates() {
        let mut cands = vec![candidate(5, 5), candidate(6, 6)];
        let seen = Seen::new(vec![(6, 6), (5, 5)]);
        assert_eq!(seen.len(), 2);
        seen.remove_from(&mut cands);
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
        assert_eq!((budget.cap(), budget.rescored()), (10, 4));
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
        match order.0 {
            Kind::Strict { last } => last,
            _ => unreachable!("strict only"),
        }
    }

    #[test]
    fn strict_drops_rows_closer_than_the_last_one_handed_out() {
        let mut order = Order::strict();
        let mut batch = rows(&[1.0, 2.0, 3.0]);
        order.settle(&mut batch);
        assert_eq!(batch.len(), 3, "nothing handed out yet");
        assert_eq!(last(&order), 3.0);

        let mut batch = rows(&[2.0, 3.0, 5.0, f32::NAN]);
        order.settle(&mut batch);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].1, 3.0, "a tie with the last one stays");
        assert_eq!(last(&order), 5.0, "the last one before the NaN");

        let mut batch = rows(&[4.0, f32::NAN]);
        order.settle(&mut batch);
        assert_eq!(batch.len(), 1, "4 is closer than 5");
        assert!(batch[0].1.is_nan());
        assert_eq!(last(&order), 5.0, "a NaN is never remembered");

        let mut batch = rows(&[1.0]);
        order.settle(&mut batch);
        assert!(batch.is_empty());
        assert_eq!(last(&order), 5.0, "an empty batch keeps it");
    }

    #[test]
    fn relaxed_and_single_serve_every_batch_as_it_is() {
        for mut order in [
            Order::relaxed(),
            Order::single(false),
            Order::single(true),
        ] {
            let mut batch = rows(&[1.0, 5.0]);
            order.settle(&mut batch);
            let mut batch = rows(&[2.0, 3.0]);
            order.settle(&mut batch);
            assert_eq!(batch.len(), 2);
        }
    }

    #[test]
    fn only_a_single_batch_is_bounded_and_only_it_can_prune() {
        let flags =
            |o: Order| (o.bounded(), o.iterative(), o.prunes());
        assert_eq!(flags(Order::single(true)), (true, false, true));
        assert_eq!(flags(Order::single(false)), (true, false, false));
        assert_eq!(flags(Order::relaxed()), (false, true, false));
        assert_eq!(flags(Order::strict()), (false, true, false));
    }

    fn ranked(n: u32) -> impl ExactSizeIterator<Item = Head> {
        (0..n).map(|i| (i, 10 + i))
    }

    #[test]
    fn lists_take_stops_at_the_end_and_all_probed_needs_the_total() {
        let mut lists = Lists::new(ranked(5), 3);
        assert_eq!(lists.take(2), [(0, 10), (1, 11)]);
        assert!(!lists.done());
        assert_eq!(lists.take(usize::MAX), [(2, 12)]);
        assert!(lists.done());
        assert!(lists.take(1).is_empty());
        assert_eq!((lists.probed(), lists.len()), (3, 3));
        assert!(!lists.all_probed(), "`off` kept 3 of 5 lists");

        let mut lists = Lists::new(ranked(1), usize::MAX);
        assert_eq!(lists.len(), 1);
        lists.take(1);
        assert!(lists.all_probed());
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
        assert_eq!(offsets(pending.fetched()), [slice[1], slice[2]]);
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
        assert!(!pending.kept_all());
    }
}
