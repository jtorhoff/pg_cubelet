//! The block scan of a list page and the error-bound early stop of
//! the rescore, as plain functions over page bytes and numbers (no
//! Postgres: `scan` supplies the buffers and the heap).
//!
//! Papers: André et al., Cache locality is not enough:
//! high-performance nearest neighbor search with product quantization
//! fast scan, VLDB 2015 (blocks of codes scanned with table lookups,
//! no per-record call); Gao & Long, RaBitQ, SIGMOD 2024 (rerank in
//! estimate order and skip a candidate whose error bound cannot beat
//! the current k-th exact distance). Clean-room from the papers.
//!
//! **Scan**: [`scan_page`] runs the kernel over each block of a page,
//! scores the live lanes ([`score_page_block`]) and admits those
//! whose key beats the admission bound `theta` of the candidate
//! buffer; a block with no admitted lane costs no candidate work, and
//! a block no record of which passes the pushed filter is not scored
//! at all.
//!
//! **Rescore**: [`rescore_progressive`] walks the candidates best
//! estimate first, in batches, keeps the k-th best exact distance
//! `tau` found so far and skips a candidate whose bound `lo` is not
//! below it. The bound is the estimator's `err` times
//! [`rabitq::PRUNE_MARGIN`]: a skipped candidate would have
//! had to beat `tau` with an estimate off by more than 3.8 sigma.
//! That certifies the pool's exact top `k` (`max(10, pool / 10)`),
//! not the `LIMIT`: the walk goes on until `floor` rows are found, so
//! a `LIMIT` up to that many rows is filled, but the ranks after `k`
//! are the rows it fetched, in exact order. It ends at the latest
//! when the buffer is spent (the cap).

#![forbid(unsafe_code)]

use super::{
    kernel::{BLOCK_MAX_LANES, Kernel},
    metric::Metric,
    pages::{BlockScalars, ListPage},
    rabitq::{self, BlockInput, BlockScores, QueryPrep},
};

/// Candidates fetched between two updates of `tau`.
pub(crate) const RESCORE_BATCH: usize = 32;

/// Ascending order with a NaN last whatever its sign: `total_cmp`
/// puts a NaN with the sign bit set (what x86 arithmetic makes of
/// `inf - inf`) before every number.
pub(crate) fn nan_last(
    a: f32,
    b: f32,
) -> std::cmp::Ordering {
    a.is_nan().cmp(&b.is_nan()).then_with(|| a.total_cmp(&b))
}

/// One scored record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) tid: (u32, u16),
    /// The key from the estimate (ascending is better: squared L2,
    /// negated inner product, cosine distance).
    pub(crate) est: f32,
    /// The key at the pruning bound, no more than the exact key if
    /// the bound holds (an L2 bound is clamped at 0, so it can
    /// exceed a negative `est`); `-inf` when the scan does not
    /// prune.
    pub(crate) lo: f32,
}

/// What a scan sums up for `cubelet.last_scan_stats()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScanCounters {
    /// Records scored: live, and passing the pushed filter.
    pub(crate) scanned: u64,
    /// Records that entered the candidate buffer.
    pub(crate) admitted: u64,
    /// Blocks no record of which was admitted.
    pub(crate) blocks_skipped: u64,
}

/// The candidates of the probed lists: all of them, or the best `cap`
/// by estimate.
pub(crate) struct CandBuf {
    cands: Vec<Candidate>,
    cap: usize,
    theta: f32,
}

impl CandBuf {
    /// Keeps every candidate: an iterative scan deepens past any
    /// pool.
    pub(crate) fn unbounded() -> CandBuf {
        CandBuf {
            cands: Vec::new(),
            cap: 0,
            theta: f32::INFINITY,
        }
    }

    /// Keeps the best `cap` by estimate (`cap` at least 1).
    pub(crate) fn best(cap: usize) -> CandBuf {
        CandBuf::best_below(cap, f32::INFINITY)
    }

    /// [`best`](Self::best) of those with an estimate below `theta`.
    pub(crate) fn best_below(
        cap: usize,
        theta: f32,
    ) -> CandBuf {
        CandBuf {
            cands: Vec::new(),
            cap: cap.max(1),
            theta,
        }
    }

    /// A record is admitted when its estimate is below this (or a
    /// NaN): infinite until the buffer first holds twice its cap,
    /// then the `cap`-th best estimate seen at the last trim.
    pub(crate) fn theta(&self) -> f32 {
        self.theta
    }

    pub(crate) fn push(
        &mut self,
        c: Candidate,
    ) {
        self.cands.push(c);
    }

    /// Cuts the buffer to its `cap` best, unsorted.
    fn keep_best(&mut self) {
        self.cands.select_nth_unstable_by(self.cap - 1, |a, b| {
            nan_last(a.est, b.est)
        });
        self.cands.truncate(self.cap);
    }

    /// Cuts a buffer of twice its cap back to the cap and tightens
    /// `theta`.
    pub(crate) fn trim_if_full(&mut self) {
        if self.cap > 0 && self.cands.len() >= 2 * self.cap {
            self.keep_best();
            // A NaN at the cap-th place (fewer real keys than the
            // cap) bounds nothing.
            let worst = self.cands[self.cap - 1].est;
            self.theta = if worst.is_nan() {
                f32::INFINITY
            } else {
                worst
            };
        }
    }

    #[cfg_attr(not(test), allow(dead_code))] // tests
    pub(crate) fn len(&self) -> usize {
        self.cands.len()
    }

    /// The best `cap` candidates, unsorted, for a bounded buffer;
    /// everything for an unbounded one.
    pub(crate) fn into_candidates(mut self) -> Vec<Candidate> {
        if self.cap > 0 && self.cands.len() > self.cap {
            self.keep_best();
        }

        self.cands
    }
}

/// How a page's blocks are scored.
pub(crate) struct Scoring<'a> {
    pub(crate) kernel: Kernel,
    pub(crate) prep: &'a QueryPrep,
    pub(crate) metric: Metric,
    /// `D`, the code width in bits.
    pub(crate) dp: usize,
    /// Compute the pruning bound (else candidates carry `lo =
    /// -inf`).
    pub(crate) with_lo: bool,
}

/// Whether a key passes the admission bound: below `theta`, or a NaN
/// (an overflowing vector: the exact rescore decides it). `theta`
/// itself is never NaN (see [`CandBuf::trim_if_full`]).
#[inline(always)]
fn admitted(
    est: f32,
    theta: f32,
) -> bool {
    est < theta || est.is_nan()
}

/// Whether any key of `est` is admitted: an OR over the lanes, which
/// the compiler turns into vector compares.
fn any_admitted(
    est: &[f32],
    theta: f32,
) -> bool {
    est.iter()
        .fold(0u32, |any, e| any | u32::from(admitted(*e, theta)))
        != 0
}

/// Scores the keys of the live records of `page`'s block `b` into
/// `scores`, for the scan and the build's calibration alike. Returns
/// what it scored, held in `acc` and `scalars`, for
/// [`rabitq::score_block_bounds`].
#[inline]
fn score_page_block<'s>(
    page: &ListPage<'_>,
    b: usize,
    scoring: &Scoring<'_>,
    acc: &'s mut [u32; BLOCK_MAX_LANES],
    scalars: &'s mut BlockScalars,
    scores: &mut BlockScores,
) -> BlockInput<'s> {
    let live = page.block_live(b);
    scoring.kernel.acc_block(
        &scoring.prep.lut,
        page.block_rows(b),
        page.lanes(),
        acc,
    );
    page.block_scalars(b, scalars);
    let input = BlockInput {
        acc: &acc[..live],
        pb: &scalars.pb[..live],
        dot: &scalars.dot[..live],
        rnorm: &scalars.rnorm[..live],
        rc: &scalars.rc[..live],
    };
    rabitq::score_block_keys(
        scoring.metric,
        scoring.prep,
        scoring.dp,
        &input,
        scores,
    );

    input
}

/// Every record's key on `page`, in record order, into `out`: the
/// estimates [`scan_page`] scores (no filter, nothing dropped), for
/// the build's calibration.
pub(crate) fn page_keys(
    page: &ListPage<'_>,
    scoring: &Scoring<'_>,
    out: &mut Vec<f32>,
) {
    out.clear();
    let mut acc = [0u32; BLOCK_MAX_LANES];
    let mut scalars = BlockScalars::new();
    let mut scores = BlockScores::new();

    for b in 0..page.n_blocks() {
        let input = score_page_block(
            page,
            b,
            scoring,
            &mut acc,
            &mut scalars,
            &mut scores,
        );
        out.extend_from_slice(&scores.est[..input.acc.len()]);
    }
}

/// Scores every block of `page` and admits what `buf` takes. `filter`
/// is the pushed key as an inclusive range of stored filter values (a
/// NULL never matches); only a filtered index's pages have values to
/// test.
pub(crate) fn scan_page(
    page: &ListPage<'_>,
    scoring: &Scoring<'_>,
    filter: Option<(i64, i64)>,
    buf: &mut CandBuf,
    counters: &mut ScanCounters,
) {
    let lanes = page.lanes();
    let mut acc = [0u32; BLOCK_MAX_LANES];
    let mut scalars = BlockScalars::new();
    let mut scores = BlockScores::new();
    let mut lo = [0f32; BLOCK_MAX_LANES];

    for b in 0..page.n_blocks() {
        let live = page.block_live(b);
        let live_mask = if live == 64 {
            u64::MAX
        } else {
            (1u64 << live) - 1
        };
        let mask = match filter {
            Some((low, high)) => {
                live_mask & page.block_filter_mask(b, low, high)
            }
            None => live_mask,
        };
        if mask == 0 {
            counters.blocks_skipped += 1;
            continue;
        }
        counters.scanned += u64::from(mask.count_ones());
        let input = score_page_block(
            page,
            b,
            scoring,
            &mut acc,
            &mut scalars,
            &mut scores,
        );
        let est = &scores.est[..live];
        let theta = buf.theta();
        // After the first `cap` candidates nearly every block ends
        // here, on one vector compare.
        if !any_admitted(est, theta) {
            counters.blocks_skipped += 1;
            continue;
        }
        let mut admit = 0u64;
        for (r, e) in est.iter().enumerate() {
            admit |=
                u64::from(mask >> r & 1 == 1 && admitted(*e, theta))
                    << r;
        }
        if admit == 0 {
            counters.blocks_skipped += 1;
            continue;
        }
        counters.admitted += u64::from(admit.count_ones());
        if scoring.with_lo {
            rabitq::score_block_bounds(
                scoring.metric,
                scoring.prep,
                rabitq::PRUNE_MARGIN,
                &input,
                &scores,
                &mut lo[..live],
            );
        }
        let first = b * lanes;
        let mut rest = admit;
        while rest != 0 {
            let r = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            buf.push(Candidate {
                tid: page.tid(first + r),
                est: est[r],
                lo: if scoring.with_lo {
                    lo[r]
                } else {
                    f32::NEG_INFINITY
                },
            });
        }
        buf.trim_if_full();
    }
}

/// When the progressive rescore may stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The rank whose exact distance bounds the rest: a candidate is
    /// fetched only while its `lo` is below the `k`-th best
    /// exact distance found.
    pub(crate) k: usize,
    /// Rows found whatever the bound says (best estimates first; a
    /// candidate whose row is gone does not count).
    pub(crate) floor: usize,
    pub(crate) batch: usize,
}

impl Plan {
    /// For a rescore pool of `cap` rows and a floor of `floor_rows`
    /// (the `LIMIT` a scan always fills): `k`, the rank the walk
    /// certifies, is a tenth of the pool, at least 10
    /// (`rescore_multiplier = 10` is how a `LIMIT 100` is certified
    /// to its last rank).
    pub(crate) fn for_pool(
        cap: usize,
        floor_rows: usize,
    ) -> Plan {
        Plan {
            k: (cap / 10).max(10),
            floor: floor_rows.min(cap),
            batch: RESCORE_BATCH,
        }
    }
}

/// What a progressive rescore did, in terms of indices into the
/// candidate slice.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Outcome {
    /// Candidates a fetch was issued for, in fetch order (best
    /// estimate first).
    pub(crate) fetched: Vec<usize>,
    /// `(index, exact key)` of those whose row was found, in fetch
    /// order.
    pub(crate) found: Vec<(usize, f32)>,
}

/// Hands each of `rows` to `fetch`, in order, and each but the first
/// to `ahead` before, `window` places ahead of the one fetched.
pub(crate) fn fetch_all<T: Copy>(
    rows: &[T],
    window: usize,
    ahead: &mut impl FnMut(T),
    fetch: &mut impl FnMut(T),
) {
    let mut next = 0;
    for (i, &row) in rows.iter().enumerate() {
        next = next.max(i + 1);
        while next < rows.len() && next - i <= window {
            ahead(rows[next]);
            next += 1;
        }
        fetch(row);
    }
}

/// Fetches the candidates of `cands` (sorted ascending by `est`) best
/// estimate first, in batches of `plan.batch`, `exact` giving a
/// candidate's exact key (`None`: the row is gone). With `prune` off
/// every candidate is fetched. With it on, once `plan.floor` rows are
/// found, a candidate is fetched only if its `lo` is below `tau`, the
/// `plan.k`-th best exact key so far (infinite while fewer were
/// found), and the walk ends when no remaining candidate has a `lo`
/// below it. A NaN `lo` is never pruned and a NaN exact key bounds
/// nothing, whatever its sign.
///
/// `ahead` gets candidates before their fetch, each once, up to
/// `window` places ahead of the one fetched: those within the floor,
/// and past it, once `tau` is finite, those it does not rule out.
/// Each time `tau` falls it can rule out up to `window` announced
/// ones. Not every one fetched is announced: not the first, one
/// behind `window` ruled-out ones, nor one the floor takes in
/// because earlier rows were gone.
pub(crate) fn rescore_progressive(
    cands: &[Candidate],
    plan: &Plan,
    prune: bool,
    window: usize,
    ahead: &mut impl FnMut(&Candidate),
    exact: &mut impl FnMut(&Candidate) -> Option<f32>,
) -> Outcome {
    let n = cands.len();
    let lo_of = |c: &Candidate| {
        if c.lo.is_nan() {
            f32::NEG_INFINITY
        } else {
            c.lo
        }
    };
    let mut tail_lo = vec![f32::INFINITY; n + 1];
    for i in (0..n).rev() {
        tail_lo[i] = tail_lo[i + 1].min(lo_of(&cands[i]));
    }
    let k = plan.k.max(1);
    let mut best: Vec<f32> = Vec::with_capacity(k + plan.batch);
    let mut tau = f32::INFINITY;
    let mut out = Outcome::default();
    let mut i = 0;
    // The first candidate not yet announced or ruled out.
    let mut next = 0;
    while i < n {
        if prune && out.found.len() >= plan.floor && tail_lo[i] >= tau
        {
            break;
        }
        let mut taken = 0;
        while i < n && taken < plan.batch.max(1) {
            let c = &cands[i];
            if !prune
                || out.found.len() < plan.floor
                || lo_of(c) < tau
            {
                next = next.max(i + 1);
                while next < n && next - i <= window {
                    let later = &cands[next];
                    let sure = !prune
                        || out.found.len() + (next - i) < plan.floor;
                    // Nothing is ruled out yet: wait for a bound.
                    if !sure && tau == f32::INFINITY {
                        break;
                    }
                    if sure || lo_of(later) < tau {
                        ahead(later);
                    }
                    next += 1;
                }
                out.fetched.push(i);
                taken += 1;
                if let Some(key) = exact(c) {
                    out.found.push((i, key));
                    // A NaN key (an overflowing vector) is no rank:
                    // it must not take one.
                    if !key.is_nan() {
                        best.push(key);
                    }
                }
            }
            i += 1;
        }
        if best.len() >= k {
            best.sort_by(f32::total_cmp);
            best.truncate(k);
            tau = best[k - 1];
        }
    }

    out
}

// The bench includes this file by `#[path]`, which would move a
// plain `mod tests;` beside it: name the path.
#[cfg(test)]
#[path = "blockscan/tests.rs"]
mod tests;
