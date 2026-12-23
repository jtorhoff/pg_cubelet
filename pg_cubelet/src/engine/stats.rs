//! Per-index filter-value statistics: the cardinality estimate behind
//! the filtered scan's mode choice. Built at `ambuild` (which counts
//! exactly), counted anew before VACUUM splits an index built flat
//! (`engine::split`: its build saw too few rows), stored on one page
//! (`MetaPage::stats_start`), and read per filtered scan to estimate
//! the fraction of records an equality value matches; that against
//! `cubelet.mode_l_threshold` picks mode L or H.
//!
//! ## Shape
//! The [`MAX_ENTRIES`] most frequent values keep exact counts; the
//! rest collapse into `residual_count` and `residual_distinct`, whose
//! ratio estimates any other value.
//!
//! ## Accuracy limits
//! Every misestimate below errs toward mode L (exact, slower) or is
//! harmless to recall:
//! - **Inserts** aren't counted, so
//!   [`FilterStats::estimate_fraction`] divides by `total` plus the
//!   inserts since the count: a lower bound of the true fraction
//!   (off by at most `(total + those) / total`). The counter can
//!   overcount aborted inserts (`engine::insert`).
//! - **Deletes** can move a value's true fraction either way. Mode L
//!   is exact regardless; the case that costs recall (a rare value
//!   routed to H) is bounded by the residual bound, not by deletes.
//! - A value absent at build time estimates as the residual average
//!   (0 without a residual): either mode returns the right result.
//! - **Residual skew**: every residual value is outranked by all 256
//!   top entries, so its fraction is at most `1/257` (~0.4 %), and so
//!   is the average. A rare value can't be routed to H while
//!   `cubelet.mode_l_threshold >= ~1/257` (the default 0.01 is).
//! - Text values are counted by hash; a collision merges two counts
//!   (overestimating, toward L).
//!
//! `cubelet.force_scan_mode` overrides the estimator outright.
//!
//! ## Page layout
//! `n_entries: u32 | null_count: u32 | residual_distinct: u32 |
//! total: u32 | residual_count: u64 | inserted: u32 | entries:
//! [value: i64, count: u32] * n_entries`: 28 + 12 bytes per entry,
//! 3100 bytes at 256, one page.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::BinaryHeap;
#[cfg(test)]
use std::collections::HashMap;

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock},
    pages,
};

/// Top-N cutoff: 256 bounds the residual skew (module docs).
pub(crate) const MAX_ENTRIES: usize = 256;

const HEADER_SIZE: usize = 28;

const ENTRY_SIZE: usize = 12;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct FilterStats {
    /// `(stored filter value, exact build-time count)` — the top-N
    /// by count.
    pub(crate) entries: Vec<(i64, u32)>,
    /// Records whose filter column was SQL NULL (never match an
    /// equality scankey; counted so `total` still covers every
    /// indexed record).
    pub(crate) null_count: u32,
    /// Records holding a non-null value outside `entries`.
    pub(crate) residual_count: u64,
    /// Distinct non-null values outside `entries`.
    pub(crate) residual_distinct: u32,
    /// Every record counted: the metapage's `total_vectors`, or what
    /// the lists held when VACUUM counted.
    pub(crate) total: u32,
    /// The metapage's `inserted_since_build` when the count began: 0
    /// for a build's.
    pub(crate) inserted: u32,
}

impl FilterStats {
    /// Exact per-value counts over `(value, is_null)` pairs, then
    /// top-N: O(distinct) memory. The oracle of
    /// [`from_sorted`](Self::from_sorted).
    #[cfg(test)]
    pub(crate) fn compute(
        values: impl Iterator<Item = (i64, bool)>
    ) -> Self {
        let mut counts: HashMap<i64, u32> = HashMap::new();
        let mut null_count = 0u32;
        let mut total = 0u32;
        for (value, is_null) in values {
            total += 1;
            if is_null {
                null_count += 1;
            } else {
                *counts.entry(value).or_insert(0) += 1;
            }
        }

        let mut all: Vec<(i64, u32)> = counts.into_iter().collect();
        // Value ascending breaks ties so identical data stores
        // identical stats bytes.
        all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let residual: Vec<(i64, u32)> =
            all.split_off(all.len().min(MAX_ENTRIES));

        FilterStats {
            entries: all,
            null_count,
            residual_count: residual
                .iter()
                .map(|&(_, c)| c as u64)
                .sum(),
            residual_distinct: residual.len() as u32,
            total,
            inserted: 0,
        }
    }

    /// [`compute`](Self::compute) over the non-null values,
    /// ascending, and the null count: runs are counted as they pass
    /// and only the top [`MAX_ENTRIES`] kept, so memory is that, not
    /// the distinct values.
    pub(crate) fn from_sorted(
        values: impl Iterator<Item = i64>,
        null_count: u32,
    ) -> Self {
        // The next to leave on top: fewest rows, then the larger
        // value.
        let mut top: BinaryHeap<(Reverse<u32>, i64)> =
            BinaryHeap::new();
        let (mut residual_count, mut residual_distinct) =
            (0u64, 0u32);
        let mut keep = |value: i64, count: u32| {
            top.push((Reverse(count), value));
            if top.len() > MAX_ENTRIES {
                let (Reverse(count), _) =
                    top.pop().expect("past the cap");
                residual_count += u64::from(count);
                residual_distinct += 1;
            }
        };
        let (mut total, mut run) = (null_count, None::<(i64, u32)>);
        for value in values {
            total += 1;
            run = match run {
                Some((v, n)) if v == value => Some((v, n + 1)),
                Some((v, n)) => {
                    debug_assert!(v < value, "ascending");
                    keep(v, n);
                    Some((value, 1))
                }
                None => Some((value, 1)),
            };
        }
        if let Some((v, n)) = run {
            keep(v, n);
        }
        let mut entries: Vec<(i64, u32)> =
            top.into_iter().map(|(Reverse(c), v)| (v, c)).collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

        FilterStats {
            entries,
            null_count,
            residual_count,
            residual_distinct,
            total,
            inserted: 0,
        }
    }

    /// The share of records whose filter value is `value`, a lower
    /// bound: `inserted` is the metapage's `inserted_since_build`
    /// now, and what came since the count is not in it.
    pub(crate) fn estimate_fraction(
        &self,
        value: i64,
        inserted: u32,
    ) -> f64 {
        let missed = inserted.saturating_sub(self.inserted);
        let denominator = f64::from(self.total) + f64::from(missed);
        if denominator == 0.0 {
            return 0.0;
        }
        if let Some(&(_, count)) =
            self.entries.iter().find(|&&(v, _)| v == value)
        {
            return count as f64 / denominator;
        }
        if self.residual_distinct == 0 {
            return 0.0;
        }

        (self.residual_count as f64 / self.residual_distinct as f64)
            / denominator
    }

    /// The stats page's body bytes after `PageInit`'s header.
    pub(crate) fn page_body(&self) -> Vec<u8> {
        assert!(
            self.entries.len() <= MAX_ENTRIES,
            "pg_cubelet: filter stats exceed one page — MAX_ENTRIES \
             regression"
        );
        let mut body = Vec::with_capacity(
            HEADER_SIZE + self.entries.len() * ENTRY_SIZE,
        );
        body.extend_from_slice(
            &(self.entries.len() as u32).to_le_bytes(),
        );
        body.extend_from_slice(&self.null_count.to_le_bytes());
        body.extend_from_slice(&self.residual_distinct.to_le_bytes());
        body.extend_from_slice(&self.total.to_le_bytes());
        body.extend_from_slice(&self.residual_count.to_le_bytes());
        body.extend_from_slice(&self.inserted.to_le_bytes());
        for &(value, count) in &self.entries {
            body.extend_from_slice(&value.to_le_bytes());
            body.extend_from_slice(&count.to_le_bytes());
        }

        body
    }

    /// The page contents back into stats, the inverse of
    /// [`page_body`](Self::page_body). The count is checked before
    /// anything is sized from it, so a corrupt page can neither make
    /// the scan allocate gigabytes nor read past its buffer.
    pub(crate) fn parse(buf: &[u8]) -> Result<FilterStats, String> {
        if buf.len() < HEADER_SIZE {
            return Err(format!(
                "a {}-byte page has no stats header",
                buf.len()
            ));
        }
        let n_entries = pages::read_u32(buf, 0) as usize;
        if n_entries > MAX_ENTRIES {
            return Err(format!(
                "n_entries {n_entries} exceeds {MAX_ENTRIES}"
            ));
        }
        if HEADER_SIZE + n_entries * ENTRY_SIZE > buf.len() {
            return Err(format!(
                "n_entries {n_entries} runs past the {}-byte page",
                buf.len()
            ));
        }
        let null_count = pages::read_u32(buf, 4);
        let residual_distinct = pages::read_u32(buf, 8);
        let total = pages::read_u32(buf, 12);
        let residual_count = pages::read_u64(buf, 16);
        let inserted = pages::read_u32(buf, 24);
        let mut entries = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            entries.push((
                pages::read_i64(buf, off),
                pages::read_u32(buf, off + 8),
            ));
        }

        Ok(FilterStats {
            entries,
            null_count,
            residual_count,
            residual_distinct,
            total,
            inserted,
        })
    }
}

/// Writes `stats` over the stats page at `block`. A page that does
/// not end where its stats do is none, and corrupt: it is not
/// overwritten.
pub(crate) fn rewrite(
    index: Index,
    block: pg_sys::BlockNumber,
    stats: &FilterStats,
) {
    let body = stats.page_body();
    let mut page = index.read(block, Lock::Exclusive);
    let problem =
        FilterStats::parse(page.contents()).and_then(|old| {
            let end = pages::CONTENTS_OFFSET + old.page_body().len();
            let lower = page.lower();

            (lower == end).then_some(()).ok_or_else(|| {
                format!("pd_lower {lower}, its counts end at {end}")
            })
        });
    if let Err(problem) = problem {
        drop(page);
        corrupt_page(index, block, &problem)
    }
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(&body)
    });
}

/// Reads the stats page: one buffered read per filtered scan.
pub(crate) fn read(
    index: Index,
    block: pg_sys::BlockNumber,
) -> FilterStats {
    let page = index.read(block, Lock::Share);

    match FilterStats::parse(page.contents()) {
        Ok(stats) => stats,
        Err(problem) => {
            drop(page);
            corrupt_page(index, block, &problem)
        }
    }
}

fn corrupt_page(
    index: Index,
    block: pg_sys::BlockNumber,
    problem: &str,
) -> ! {
    crate::engine::buffer::corrupt!(
        index,
        "pg_cubelet: corrupt stats page at block {block} — \
         {problem}"
    )
}

/// Test-only: overwrites the stats page's `n_entries`, the corruption
/// [`read`]'s bound catches.
#[cfg(feature = "pg_test")]
pub(crate) fn test_corrupt_n_entries(
    index: Index,
    block: pg_sys::BlockNumber,
    n_entries: u32,
) {
    let mut page = index.read(block, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        image.contents_mut()[..4]
            .copy_from_slice(&n_entries.to_le_bytes())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::metapage;
    use crate::engine::testkit::Rng;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// A count by VACUUM misses only the inserts after it: neither
    /// those before, which it counted, nor rows deleted by then
    /// shrink the estimate.
    #[test]
    fn a_count_misses_only_what_came_after_it() {
        let stats = FilterStats {
            inserted: 1_000_000,
            ..FilterStats::from_sorted(
                (0..2_000).map(|i| i / 1_000),
                0,
            )
        };
        assert_eq!(stats.estimate_fraction(1, 1_000_000), 0.5);
        assert_eq!(stats.estimate_fraction(1, 1_002_000), 0.25);
        // A counter behind the page's: none missed.
        assert_eq!(stats.estimate_fraction(1, 5), 0.5);
    }

    /// Counting sorted runs keeps what exact counts do, with ties
    /// across the cap and nulls.
    #[test]
    fn sorted_runs_give_the_exact_stats() {
        for seed in 0..6 {
            let mut rng = Rng::new(seed);
            let n = 3_000 + 500 * seed as usize;
            let distinct = 200 + 60 * seed as usize;
            let pairs: Vec<(i64, bool)> = (0..n)
                .map(|_| {
                    let v = (rng.u64() % distinct as u64) as i64;
                    // Small counts tie around the 256th place.
                    (v - 100, rng.u64().is_multiple_of(9))
                })
                .collect();
            let want = FilterStats::compute(pairs.iter().copied());
            let mut values: Vec<i64> =
                pairs.iter().filter(|p| !p.1).map(|p| p.0).collect();
            values.sort_unstable();
            let nulls = pairs.iter().filter(|p| p.1).count() as u32;
            let got =
                FilterStats::from_sorted(values.into_iter(), nulls);
            assert_eq!(got.entries, want.entries, "seed {seed}");
            assert_eq!(
                (
                    got.null_count,
                    got.residual_count,
                    got.residual_distinct,
                    got.total
                ),
                (
                    want.null_count,
                    want.residual_count,
                    want.residual_distinct,
                    want.total
                ),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn exact_counts_when_under_cap() {
        let values: Vec<(i64, bool)> =
            (0..100).map(|i| ((i % 4) as i64, false)).collect();
        let stats = FilterStats::compute(values.into_iter());
        assert_eq!(stats.total, 100);
        assert_eq!(stats.residual_distinct, 0);
        assert_eq!(stats.residual_count, 0);
        for v in 0..4 {
            let f = stats.estimate_fraction(v, 0);
            assert!((f - 0.25).abs() < 1e-9, "value {v}: {f}");
        }
        // Absent value with no residual: definitively 0.
        assert_eq!(stats.estimate_fraction(99, 0), 0.0);
    }

    #[test]
    fn nulls_counted_but_never_match() {
        let mut values: Vec<(i64, bool)> =
            (0..90).map(|_| (7, false)).collect();
        values.extend((0..10).map(|_| (0, true)));
        let stats = FilterStats::compute(values.into_iter());
        assert_eq!(stats.total, 100);
        assert_eq!(stats.null_count, 10);
        assert!((stats.estimate_fraction(7, 0) - 0.9).abs() < 1e-9);
    }

    #[test]
    fn uncounted_inserts_shrink_the_estimate_monotonically() {
        // Uncounted inserts in the denominator only shrink an
        // estimate.
        let values: Vec<(i64, bool)> =
            (0..100).map(|i| ((i % 4) as i64, false)).collect();
        let stats = FilterStats::compute(values.into_iter());
        assert!((stats.estimate_fraction(1, 0) - 0.25).abs() < 1e-9);
        assert!(
            (stats.estimate_fraction(1, 100) - 0.125).abs() < 1e-9
        );
        let mut prev = f64::MAX;
        for inserted in [0u32, 1, 10, 100, 10_000] {
            let est = stats.estimate_fraction(1, inserted);
            assert!(
                est <= prev,
                "estimate must never grow with inserts"
            );
            prev = est;
        }
        // An empty build with later inserts estimates 0 (mode L).
        let empty = FilterStats::compute(std::iter::empty());
        assert_eq!(empty.estimate_fraction(1, 50), 0.0);
    }

    #[test]
    fn residual_average_for_values_past_the_cap() {
        // MAX_ENTRIES frequent values (10 records each) + 100 rare
        // distinct values (1 each): the rare ones fall in the
        // residual and estimate as its average.
        let mut values: Vec<(i64, bool)> = Vec::new();
        for v in 0..MAX_ENTRIES as i64 {
            values.extend(std::iter::repeat_n((v, false), 10));
        }
        for v in 0..100i64 {
            values.push((1_000_000 + v, false));
        }
        let stats = FilterStats::compute(values.into_iter());
        let total = (MAX_ENTRIES * 10 + 100) as f64;
        assert_eq!(stats.residual_distinct, 100);
        assert_eq!(stats.residual_count, 100);
        // A top-N value: exact.
        assert!(
            (stats.estimate_fraction(3, 0) - 10.0 / total).abs()
                < 1e-9
        );
        // A residual value: the residual average (1/total each here).
        assert!(
            (stats.estimate_fraction(1_000_005, 0) - 1.0 / total)
                .abs()
                < 1e-9
        );
        // An absent value: also the residual average.
        assert!(
            (stats.estimate_fraction(-42, 0) - 1.0 / total).abs()
                < 1e-9
        );
    }

    #[test]
    fn page_body_round_trips_through_manual_decode() {
        let values: Vec<(i64, bool)> = vec![
            (5, false),
            (5, false),
            (9, false),
            (0, true),
            (5, false),
        ];
        let stats = FilterStats::compute(values.into_iter());
        let body = stats.page_body();
        // Decode with the same offsets `read` uses (sans the page
        // header).
        assert_eq!(
            pages::read_u32(&body, 0),
            stats.entries.len() as u32
        );
        assert_eq!(pages::read_u32(&body, 4), 1); // null_count
        assert_eq!(pages::read_u32(&body, 12), 5); // total
        // top value
        assert_eq!(pages::read_i64(&body, HEADER_SIZE), 5);
        // its count
        assert_eq!(pages::read_u32(&body, HEADER_SIZE + 8), 3);
    }

    #[test]
    fn empty_input_estimates_zero() {
        let stats = FilterStats::compute(std::iter::empty());
        assert_eq!(stats.estimate_fraction(1, 0), 0.0);
    }

    fn stats_of(
        entries: usize,
        rng: &mut Rng,
    ) -> FilterStats {
        FilterStats {
            entries: (0..entries)
                .map(|_| (rng.u64() as i64, rng.u64() as u32))
                .collect(),
            null_count: rng.u64() as u32,
            residual_count: rng.u64(),
            residual_distinct: rng.u64() as u32,
            total: rng.u64() as u32,
            inserted: rng.u64() as u32,
        }
    }

    fn page_of(
        body: &[u8],
        len: usize,
    ) -> Vec<u8> {
        let mut page = vec![0u8; len];
        let n = body.len().min(len);
        page[..n].copy_from_slice(&body[..n]);

        page
    }

    #[test]
    fn parse_gives_back_what_the_writer_stores() {
        let mut rng = Rng::new(0x57A7);
        let usable = metapage::usable_page_bytes();
        for entries in [0, 1, 2, 100, MAX_ENTRIES - 1, MAX_ENTRIES] {
            let stats = stats_of(entries, &mut rng);
            let page = page_of(&stats.page_body(), usable);
            assert_eq!(
                FilterStats::parse(&page).as_ref(),
                Ok(&stats),
                "{entries}"
            );
        }
        let computed = FilterStats::compute(
            (0..5_000).map(|i| ((i * i % 997) as i64, i % 41 == 0)),
        );
        let page = page_of(&computed.page_body(), usable);
        assert_eq!(FilterStats::parse(&page).as_ref(), Ok(&computed));
    }

    fn refusal(buf: &[u8]) -> String {
        match FilterStats::parse(buf) {
            Err(problem) => problem,
            Ok(stats) => {
                panic!("accepted {} entries", stats.entries.len())
            }
        }
    }

    /// The count is checked before anything is sized from it: one the
    /// writer never stores (`MAX_ENTRIES`), or more than the
    /// buffer holds, is refused.
    #[test]
    fn parse_refuses_a_count_the_writer_never_stores_or_the_page_cannot_hold()
     {
        let mut rng = Rng::new(0xB0_0D);
        let usable = metapage::usable_page_bytes();
        let mut with_count = |n: u32, len: usize| {
            let mut page = page_of(
                &stats_of(MAX_ENTRIES, &mut rng).page_body(),
                len,
            );
            page[0..4].copy_from_slice(&n.to_le_bytes());
            page
        };
        for n in
            [MAX_ENTRIES as u32 + 1, 10_000, u32::MAX / 2, u32::MAX]
        {
            let problem = refusal(&with_count(n, usable));
            assert!(
                problem.contains(&n.to_string())
                    && problem.contains(&MAX_ENTRIES.to_string()),
                "{problem}"
            );
        }
        assert!(
            FilterStats::parse(&with_count(
                MAX_ENTRIES as u32,
                usable
            ))
            .is_ok()
        );

        // Within MAX_ENTRIES but past a short buffer: the last
        // entry's last byte decides.
        let end = |n: usize| HEADER_SIZE + n * ENTRY_SIZE;
        assert!(FilterStats::parse(&with_count(10, end(10))).is_ok());
        let problem = refusal(&with_count(10, end(10) - 1));
        assert!(
            problem.contains("10") && problem.contains("page"),
            "{problem}"
        );
        refusal(&with_count(1, HEADER_SIZE));

        // No header at all.
        for len in [0, 1, 4, HEADER_SIZE - 1] {
            refusal(&vec![0xFF; len]);
        }
        assert_eq!(
            FilterStats::parse(&[0; HEADER_SIZE]).as_ref(),
            Ok(&FilterStats::compute(std::iter::empty()))
        );
    }

    /// Random pages, valid pages with flipped bytes and rewritten
    /// counts, and truncated buffers: the parser answers `Err` or
    /// stats whose entries are what the header counts and the page
    /// holds, never panics, and allocates no more than a page's
    /// worth.
    #[test]
    fn parse_survives_random_and_mutated_pages() {
        let mut rng = Rng::new(0x57A7_F022);
        let usable = metapage::usable_page_bytes();
        let (mut parsed, mut refused) = (0usize, 0usize);
        for round in 0..10_000 {
            let mut len = usable;
            let mut page = match round % 5 {
                0 => (0..usable).map(|_| rng.u64() as u8).collect(),
                1 | 2 => {
                    let stats = stats_of(
                        rng.below(MAX_ENTRIES + 1),
                        &mut rng,
                    );
                    let mut page =
                        page_of(&stats.page_body(), usable);
                    for _ in 0..=rng.below(8) {
                        let at = if round % 5 == 1 {
                            rng.below(usable)
                        } else {
                            rng.below(HEADER_SIZE)
                        };
                        page[at] ^= 1 << rng.below(8);
                    }
                    page
                }
                3 => {
                    let n = [
                        0,
                        1,
                        MAX_ENTRIES as u32 - 1,
                        MAX_ENTRIES as u32,
                        MAX_ENTRIES as u32 + 1,
                        u32::MAX,
                    ][rng.below(6)];
                    let mut page = page_of(
                        &stats_of(MAX_ENTRIES, &mut rng).page_body(),
                        usable,
                    );
                    page[0..4].copy_from_slice(&n.to_le_bytes());
                    page
                }
                _ => {
                    len = rng.below(usable + 1);
                    page_of(
                        &stats_of(
                            rng.below(MAX_ENTRIES + 1),
                            &mut rng,
                        )
                        .page_body(),
                        usable,
                    )
                }
            };
            page.truncate(len);
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                FilterStats::parse(&page)
            }));
            let Ok(result) = outcome else {
                panic!(
                    "FilterStats::parse panicked on round {round} \
                     (kind {})",
                    round % 5
                );
            };
            let claimed = (page.len() >= 4)
                .then(|| pages::read_u32(&page, 0) as usize);
            let consistent = page.len() >= HEADER_SIZE
                && claimed.is_some_and(|n| {
                    n <= MAX_ENTRIES
                        && HEADER_SIZE + n * ENTRY_SIZE <= page.len()
                });
            match result {
                Ok(stats) => {
                    assert!(
                        consistent,
                        "round {round}: accepted a count the page \
                         cannot hold"
                    );
                    assert_eq!(
                        Some(stats.entries.len()),
                        claimed,
                        "round {round}"
                    );
                    assert!(
                        stats.entries.capacity() <= MAX_ENTRIES,
                        "round {round}"
                    );
                    parsed += 1;
                }
                Err(_) => {
                    assert!(
                        !consistent,
                        "round {round}: refused a consistent page"
                    );
                    refused += 1;
                }
            }
        }
        assert!(
            parsed > 1_000 && refused > 1_000,
            "{parsed} parsed, {refused} refused"
        );
    }
}
