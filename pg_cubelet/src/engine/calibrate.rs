//! Build-time calibration of a clustered index's default probe count
//! and rescore pool.
//!
//! The build holds every centroid and code, and reads its vectors
//! through [`Rows`], so it can search the `(nprobe, pool)` grid for
//! the cheapest pair whose recall@10 reaches `target_recall`. Sample
//! rows stand in for queries and are left out of their own search (a
//! row is neither its own neighbour nor a candidate); their exact
//! neighbours come from the rescore's own `exact_distance`; each
//! probe count is scanned once with the scan's `Scorer`, which serves
//! every pool because the rescore is exact. A pair must reach the
//! target plus [`CALIB_OFFSET`], and the winner's probe count is then
//! bisected toward the grid value below it. Counts stay integers
//! until the last comparison, so the result is the same for any
//! worker count.

#![forbid(unsafe_code)]

use std::{collections::BTreeSet, sync::OnceLock, thread};

use super::{
    blockscan::nan_last,
    kernel::Kernel,
    metric::{Metric, exact_distance},
    rng::{SplitMix64, domain},
    rotation::Rotation,
    rows::Rows,
    scan::Scorer,
};

pub(crate) const TOP_K: usize = 10;
/// Nearest rows kept per sample query; ties with the tenth beyond it
/// are ignored.
pub(crate) const TRUTH_KEPT: usize = 32;
/// Below this a sample of [`MIN_SAMPLES`] would be a tenth of the
/// table.
pub(crate) const MIN_ROWS: usize = 500;
pub(crate) const MAX_SAMPLES: usize = 200;
pub(crate) const MIN_SAMPLES: usize = 50;
pub(crate) const SAMPLE_ROW_DIVISOR: usize = 50;
/// Sample queries times rows for the exact pass: 200 over a million,
/// 1.7 s with 8 workers at 768-d.
pub(crate) const TRUTH_BUDGET: u64 = 200_000_000;
pub(crate) const NPROBE_GRID: [u32; 10] =
    [8, 12, 16, 25, 37, 50, 75, 100, 150, 200];
pub(crate) const POOL_GRID: [u32; 6] =
    [100, 200, 300, 500, 1000, 2000];
/// One rescored row in scanned codes; measured 55 (`STORAGE PLAIN`)
/// to 170 (TOAST) at 768-d.
pub(crate) const RESCORE_COST: f64 = 100.0;
pub(crate) const BEST_EFFORT_SLACK: f64 = 0.005;
/// A pair reaches the target when the sample's recall, less this many
/// standard errors, does: a fresh query set then misses it about one
/// time in forty.
pub(crate) const MARGIN_SIGMAS: f64 = 2.0;
/// Table rows read 0.01 to 0.04 above held-out queries on wiki_dpr,
/// so a pair must reach `target + CALIB_OFFSET` on the sample. One
/// constant for every data set.
pub(crate) const CALIB_OFFSET: f64 = 0.01;
/// Probe counts tried between the last grid value that misses and the
/// first that reaches.
pub(crate) const REFINE_EVALUATIONS: usize = 4;

/// Per-query hits (`0..=TOP_K`) summed and squared over the sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) sum: u64,
    pub(crate) sum_sq: u64,
    pub(crate) queries: u32,
}

/// The target plus [`CALIB_OFFSET`], at most halfway to 1.0: a target
/// of 0.99 asks for 0.995, not for an unreachable 1.0.
pub(crate) fn goal(target: f64) -> f64 {
    (target + CALIB_OFFSET).min(f64::midpoint(target, 1.0))
}

/// The bars a pair is held to, against the sample's mean less
/// [`MARGIN_SIGMAS`] standard errors: the goal is preferred, the
/// floor taken when no pair reaches the goal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Aim {
    pub(crate) goal: f64,
    pub(crate) floor: f64,
}

impl Aim {
    pub(crate) fn of(target: f64) -> Aim {
        Aim {
            goal: goal(target),
            floor: target,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Chosen {
    pub(crate) nprobe: u32,
    pub(crate) pool: u32,
    pub(crate) stats: Stats,
    pub(crate) reached: bool,
    pub(crate) levels_scanned: usize,
    /// Index of `nprobe` in the levels searched.
    pub(crate) level: usize,
    /// The bar the pair clears; `None` for a best effort.
    pub(crate) held_to: Option<f64>,
}

pub(crate) struct Built<'a> {
    pub(crate) metric: Metric,
    pub(crate) seed: u64,
    pub(crate) kernel: Kernel,
    pub(crate) dim: usize,
    pub(crate) centroids: &'a [Vec<f32>],
    pub(crate) lists: &'a [Vec<u32>],
    /// `code_bytes` per row, little-endian words, in row order.
    pub(crate) codes: &'a [u8],
    pub(crate) rnorm: &'a [f32],
    pub(crate) dot: &'a [f32],
    pub(crate) rc: &'a [f32],
}

pub(crate) struct Settings {
    pub(crate) target: f64,
    /// Search the probe count only, for this pool.
    pub(crate) pinned_pool: Option<u32>,
    pub(crate) workers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Outcome {
    pub(crate) nprobe: u32,
    pub(crate) pool: u32,
    pub(crate) recall: f64,
    pub(crate) samples: u32,
    pub(crate) reached: bool,
    pub(crate) levels_scanned: usize,
    pub(crate) refine_probes: usize,
}

impl Stats {
    pub(crate) fn of_hits(hits: &[u8]) -> Stats {
        hits.iter().fold(Stats::default(), |s, &h| Stats {
            sum: s.sum + u64::from(h),
            sum_sq: s.sum_sq + u64::from(h) * u64::from(h),
            queries: s.queries + 1,
        })
    }

    pub(crate) fn mean(&self) -> f64 {
        if self.queries == 0 {
            return 0.0;
        }
        self.sum as f64 / (TOP_K as f64 * f64::from(self.queries))
    }

    pub(crate) fn std_err(&self) -> f64 {
        if self.queries < 2 {
            return f64::INFINITY;
        }
        let n = u128::from(self.queries);
        let spread = u128::from(self.sum_sq) * n
            - u128::from(self.sum) * u128::from(self.sum);
        let variance = spread as f64
            / (n * (n - 1)) as f64
            / (TOP_K * TOP_K) as f64;
        (variance / n as f64).sqrt()
    }

    /// The mean less [`MARGIN_SIGMAS`] standard errors: what the
    /// target is held against.
    pub(crate) fn lower_bound(&self) -> f64 {
        self.mean() - MARGIN_SIGMAS * self.std_err()
    }
}

pub(crate) fn sample_size(rows: usize) -> usize {
    let by_rows = rows / SAMPLE_ROW_DIVISOR;
    MAX_SAMPLES
        .min(by_rows)
        .min(budget_samples(rows))
        .max(MIN_SAMPLES)
}

/// Queries the exact pass can afford against `rows` rows (see
/// [`TRUTH_BUDGET`]).
fn budget_samples(rows: usize) -> usize {
    usize::try_from(TRUTH_BUDGET / rows.max(1) as u64)
        .unwrap_or(usize::MAX)
}

/// How many of the user's own queries (`calibration_queries`) a build
/// draws for `rows` table rows: as many as [`sample_size`] allows a
/// table of any size, so a few hundred real queries are all used.
pub(crate) fn query_sample_size(rows: usize) -> usize {
    MAX_SAMPLES.min(budget_samples(rows)).max(MIN_SAMPLES)
}

/// Floyd's algorithm: `count` distinct rows without building a
/// permutation of the table.
pub(crate) fn sample_rows(
    rows: usize,
    count: usize,
    seed: u64,
) -> Vec<u32> {
    let count = count.min(rows);
    let mut rng = SplitMix64::for_domain(seed, domain::CALIBRATION);
    let mut chosen = BTreeSet::new();
    for j in rows - count..rows {
        let t = rng.next_bounded(j as u32 + 1);
        if !chosen.insert(t) {
            chosen.insert(j as u32);
        }
    }
    chosen.into_iter().collect()
}

pub(crate) fn nprobe_levels(n_lists: usize) -> Vec<u32> {
    let n_lists = n_lists.max(1) as u64;
    let mut grid: Vec<u64> =
        NPROBE_GRID.iter().map(|&n| u64::from(n)).collect();
    let (mut at, mut half_step) = (200u64, true);
    while at < n_lists {
        at = if half_step {
            at * 3 / 2
        } else {
            at * 4 / 3
        };
        half_step = !half_step;
        grid.push(at);
    }
    let mut levels: Vec<u32> = grid
        .into_iter()
        .filter(|&n| n < n_lists)
        .map(|n| n as u32)
        .collect();
    levels.push(n_lists as u32);
    levels
}

pub(crate) fn pair_cost(
    nprobe: u32,
    pool: u32,
    rows_per_list: f64,
) -> f64 {
    f64::from(nprobe) * rows_per_list + RESCORE_COST * f64::from(pool)
}

struct Seen {
    cost: f64,
    nprobe: u32,
    pool: u32,
    stats: Stats,
    level: usize,
}

/// `evaluate(level index)` returns one [`Stats`] per pool; levels are
/// scanned lazily. The cheapest pair reaching the goal wins and stops
/// the search at the first level that cannot cost less; failing that
/// the cheapest reaching the floor (every level scanned); failing
/// that the cheapest near the best mean.
pub(crate) fn search(
    levels: &[u32],
    pools: &[u32],
    rows_per_list: f64,
    aim: Aim,
    mut evaluate: impl FnMut(usize) -> Vec<Stats>,
) -> Chosen {
    let cheapest_pool = pools.iter().copied().min().unwrap_or(0);
    let mut seen: Vec<Seen> = Vec::new();
    let mut goal_at: Option<usize> = None;
    let mut floor_at: Option<usize> = None;
    let mut levels_scanned = 0;
    for (level, &nprobe) in levels.iter().enumerate() {
        if let Some(h) = goal_at
            && pair_cost(nprobe, cheapest_pool, rows_per_list)
                >= seen[h].cost
        {
            break;
        }
        let stats = evaluate(level);
        levels_scanned += 1;
        for (&pool, stats) in pools.iter().zip(stats) {
            let cost = pair_cost(nprobe, pool, rows_per_list);
            let bound = stats.lower_bound();
            seen.push(Seen {
                cost,
                nprobe,
                pool,
                stats,
                level,
            });
            let at = seen.len() - 1;
            let cheaper = |held: Option<usize>| {
                held.is_none_or(|h| cost < seen[h].cost)
            };
            if bound >= aim.goal && cheaper(goal_at) {
                goal_at = Some(at);
            }
            if bound >= aim.floor && cheaper(floor_at) {
                floor_at = Some(at);
            }
        }
    }
    let (held_to, at) = match (goal_at, floor_at) {
        (Some(h), _) => (Some(aim.goal), h),
        (None, Some(f)) => (Some(aim.floor), f),
        (None, None) => {
            let best = seen
                .iter()
                .map(|e| e.stats.mean())
                .fold(f64::NEG_INFINITY, f64::max);
            let near =
                |e: &Seen| e.stats.mean() >= best - BEST_EFFORT_SLACK;
            let mut cheapest: Option<usize> = None;
            for (i, e) in seen.iter().enumerate() {
                if near(e)
                    && cheapest.is_none_or(|c| e.cost < seen[c].cost)
                {
                    cheapest = Some(i);
                }
            }
            (None, cheapest.unwrap_or(0))
        }
    };
    let Seen {
        nprobe,
        pool,
        stats,
        level,
        ..
    } = seen[at];
    Chosen {
        nprobe,
        pool,
        stats,
        reached: held_to.is_some(),
        levels_scanned,
        level,
        held_to,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Refined {
    pub(crate) nprobe: u32,
    pub(crate) stats: Stats,
    pub(crate) evaluations: usize,
}

/// Bisects `(lo, hi]` for the smallest probe count reaching `bar` at
/// the chosen pool; `lo` misses it, `hi` reached it with `hi_stats`.
/// At most [`REFINE_EVALUATIONS`] probes, each held to the grid's
/// margin, so the count returned has been seen to reach the bar (the
/// smallest one when the bracket is no wider than
/// 2^[`REFINE_EVALUATIONS`] and recall rises with the probe count).
pub(crate) fn refine(
    lo: u32,
    hi: u32,
    hi_stats: Stats,
    bar: f64,
    mut probe: impl FnMut(u32) -> Stats,
) -> Refined {
    let (mut lo, mut hi, mut stats, mut evaluations) =
        (lo, hi, hi_stats, 0);
    while hi.saturating_sub(lo) > 1
        && evaluations < REFINE_EVALUATIONS
    {
        let mid = lo + (hi - lo) / 2;
        let at_mid = probe(mid);
        evaluations += 1;
        if at_mid.lower_bound() >= bar {
            (hi, stats) = (mid, at_mid);
        } else {
            lo = mid;
        }
    }
    Refined {
        nprobe: hi,
        stats,
        evaluations,
    }
}

/// The truth's order, the scan's: ascending distance with a NaN last
/// whatever its sign (`total_cmp` puts one with the sign bit set
/// first: x86 makes one of `inf - inf`, aarch64 of the negated
/// inner product), then the row.
fn order(
    a: (f32, u32),
    b: (f32, u32),
) -> std::cmp::Ordering {
    nan_last(a.0, b.0).then(a.1.cmp(&b.1))
}

/// The [`TRUTH_KEPT`] nearest rows seen so far, ascending.
#[derive(Clone, Default)]
struct Nearest {
    kept: Vec<(f32, u32)>,
}

impl Nearest {
    fn offer(
        &mut self,
        dist: f32,
        row: u32,
    ) {
        let entry = (dist, row);
        if self.kept.len() == TRUTH_KEPT
            && order(entry, self.kept[TRUTH_KEPT - 1]).is_ge()
        {
            return;
        }
        let at =
            self.kept.partition_point(|&e| order(e, entry).is_lt());
        self.kept.insert(at, entry);
        self.kept.truncate(TRUTH_KEPT);
    }

    fn merge(
        &mut self,
        other: &Nearest,
    ) {
        for &(dist, row) in &other.kept {
            self.offer(dist, row);
        }
    }

    /// Every kept row within the tenth distance, ascending by row.
    fn neighbours(&self) -> Vec<u32> {
        let Some(&(tenth, _)) =
            self.kept.get(TOP_K - 1).or(self.kept.last())
        else {
            return Vec::new();
        };
        let mut rows: Vec<u32> = self
            .kept
            .iter()
            .filter(|&&(d, _)| nan_last(d, tenth).is_le())
            .map(|&(_, r)| r)
            .collect();
        rows.sort_unstable();
        rows
    }
}

/// Rows per round of the exact pass: `interrupt` runs between rounds.
const TRUTH_ROUND_ROWS: usize = 65_536;

/// The table's exact rows, for a build whose held copy is rounded
/// (`precision`): the truth is ranked on them, not on the copy.
pub(crate) trait ExactRows {
    /// Row `row`'s exact vector into `out`; `false` if it is gone
    /// (dead since the build read it), which leaves it out.
    fn read(
        &mut self,
        row: u32,
        out: &mut Vec<f32>,
    ) -> bool;
}

/// How far the held copy may be from the exact rows: the largest
/// `|x' - x|` and `|x' - x| / |x|` over them (`x'` held, `x` exact).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Rounding {
    pub(crate) abs: f32,
    pub(crate) rel: f32,
}

/// A rounded copy's exact rows and how it was rounded.
pub(crate) struct Exact<'a> {
    pub(crate) rows: &'a mut dyn ExactRows,
    pub(crate) rounding: Rounding,
}

/// How far `query`'s distance to a held row may be from its distance
/// to the exact row: `|x' - x|` for L2 (the triangle inequality),
/// `|q| |x' - x|` for inner product (Cauchy-Schwarz), and for cosine
/// the angle between `x` and `x'`, at most `asin(|x' - x| / |x|)`,
/// which bounds the change of a cosine.
fn rounding_bound(
    metric: Metric,
    query: &[f32],
    rounding: Rounding,
) -> f32 {
    match metric {
        Metric::L2 => rounding.abs,
        Metric::Ip => {
            let norm: f64 =
                query.iter().map(|&x| f64::from(x).powi(2)).sum();
            (norm.sqrt() * f64::from(rounding.abs)) as f32
        }
        Metric::Cosine if rounding.rel < 1.0 => rounding.rel.asin(),
        Metric::Cosine => f32::INFINITY,
    }
}

/// Per query, every row that can be in its exact top ten, given
/// that a held row's distance is within `eps` of the exact one
/// ([`rounding_bound`]), plus `f32`'s own rounding of both: a row
/// whose distance less that is past the tenth-smallest distance
/// plus it is out. Any batching keeps the same rows: a row is
/// dropped only past a bound that only falls.
struct CandidatePass<'a> {
    metric: Metric,
    queries: &'a [Query<'a>],
    eps: &'a [f32],
    workers: usize,
    slack: f32,
    total: Vec<Candidates>,
    next_row: u32,
}

#[derive(Clone, Default)]
struct Candidates {
    /// The [`TOP_K`] smallest upper bounds, ascending: the tenth is
    /// at least the exact tenth distance.
    upper: Vec<f32>,
    /// `(lower bound, row)` of rows not yet ruled out.
    kept: Vec<(f32, u32)>,
}

impl Candidates {
    fn tenth(&self) -> f32 {
        if self.upper.len() < TOP_K {
            f32::INFINITY
        } else {
            self.upper[TOP_K - 1]
        }
    }

    fn offer_upper(
        &mut self,
        hi: f32,
    ) {
        if hi.is_nan() {
            return;
        }
        let at = self.upper.partition_point(|&u| u <= hi);
        if at < TOP_K {
            self.upper.insert(at, hi);
            self.upper.truncate(TOP_K);
        }
    }

    /// Drops rows ruled out by the current tenth; a NaN bound stays.
    fn prune(&mut self) {
        let tenth = self.tenth();
        self.kept.retain(|&(lo, _)| lo.is_nan() || lo <= tenth);
    }

    fn merge(
        &mut self,
        other: Candidates,
    ) {
        for hi in other.upper {
            self.offer_upper(hi);
        }
        self.kept.extend(other.kept);
        self.prune();
    }
}

impl<'a> CandidatePass<'a> {
    fn new(
        metric: Metric,
        queries: &'a [Query<'a>],
        eps: &'a [f32],
        dim: usize,
        workers: usize,
    ) -> Self {
        Self {
            metric,
            queries,
            eps,
            workers,
            // Twice `gamma_n` for a dot product of `dim` terms in
            // `f32` (Higham), for the held and the exact distance.
            slack: 4.0 * (dim as f32 + 16.0) * (f32::EPSILON / 2.0),
            total: vec![Candidates::default(); queries.len()],
            next_row: 0,
        }
    }

    fn feed(
        &mut self,
        batch: &[&[f32]],
    ) {
        let (metric, queries, eps, slack, first) = (
            self.metric,
            self.queries,
            self.eps,
            self.slack,
            self.next_row as usize,
        );
        let scan = |rows: std::ops::Range<usize>| -> Vec<Candidates> {
            let mut local =
                vec![Candidates::default(); queries.len()];
            for i in rows {
                let (v, row) = (batch[i], (first + i) as u32);
                for ((c, query), &e) in
                    local.iter_mut().zip(queries).zip(eps)
                {
                    if query.leave_out == Some(row) {
                        continue;
                    }
                    let d = exact_distance(metric, query.vector, v);
                    let margin = e + slack * (1.0 + d.abs());
                    c.offer_upper(d + margin);
                    let lo = d - margin;
                    if lo.is_nan() || lo <= c.tenth() {
                        c.kept.push((lo, row));
                        if c.kept.len() >= 4096
                            && c.kept.len().is_power_of_two()
                        {
                            c.prune();
                        }
                    }
                }
            }
            for c in &mut local {
                c.prune();
            }
            local
        };
        let len = batch.len();
        let parts: Vec<Vec<Candidates>> = if self.workers <= 1 {
            vec![scan(0..len)]
        } else {
            let share = len.div_ceil(self.workers).max(1);
            thread::scope(|scope| {
                let handles: Vec<_> = (0..len)
                    .step_by(share)
                    .map(|from| {
                        let scan = &scan;
                        scope.spawn(move || {
                            scan(from..(from + share).min(len))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().expect(
                            "pg_cubelet: calibration worker panicked",
                        )
                    })
                    .collect()
            })
        };
        for part in parts {
            for (all, one) in self.total.iter_mut().zip(part) {
                all.merge(one);
            }
        }
        self.next_row += len as u32;
    }

    /// Each query's candidate rows.
    fn finish(self) -> Vec<Vec<u32>> {
        self.total
            .into_iter()
            .map(|c| c.kept.into_iter().map(|(_, row)| row).collect())
            .collect()
    }
}

/// [`exact_neighbours_of`] for a rounded held copy: candidates from
/// the copy ([`CandidatePass`]), then ranked on the exact rows, each
/// row read once, in row order. The same neighbours an exact pass
/// over the exact rows gives, but for a row gone since the build.
fn rescored_neighbours(
    vectors: &dyn Rows,
    metric: Metric,
    queries: &[Query],
    workers: usize,
    interrupt: &dyn Fn(),
    exact: &mut Exact,
) -> Vec<Vec<u32>> {
    let eps: Vec<f32> = queries
        .iter()
        .map(|q| rounding_bound(metric, q.vector, exact.rounding))
        .collect();
    let mut pass = CandidatePass::new(
        metric,
        queries,
        &eps,
        vectors.dim(),
        workers,
    );
    vectors.for_each_batch(TRUTH_ROUND_ROWS, &mut |batch| {
        pass.feed(batch);
        interrupt();
    });
    let mut pairs: Vec<(u32, u32)> = pass
        .finish()
        .into_iter()
        .enumerate()
        .flat_map(|(q, rows)| {
            rows.into_iter().map(move |r| (r, q as u32))
        })
        .collect();
    pairs.sort_unstable();
    let mut nearest = vec![Nearest::default(); queries.len()];
    let mut v = Vec::new();
    for (i, group) in pairs.chunk_by(|a, b| a.0 == b.0).enumerate() {
        let row = group[0].0;
        if i % 4096 == 4095 {
            interrupt();
        }
        if !exact.rows.read(row, &mut v) {
            continue;
        }
        for &(_, q) in group {
            let q = q as usize;
            nearest[q].offer(
                exact_distance(metric, queries[q].vector, &v),
                row,
            );
        }
    }
    nearest.iter().map(Nearest::neighbours).collect()
}

/// A calibration query; `leave_out` is the table row it copies, left
/// out of its search as neighbour and as candidate.
#[derive(Clone, Copy)]
pub(crate) struct Query<'a> {
    pub(crate) vector: &'a [f32],
    pub(crate) leave_out: Option<u32>,
}

#[cfg(test)]
pub(crate) fn sample_queries<'a>(
    vectors: &[&'a [f32]],
    sample: &[u32],
) -> Vec<Query<'a>> {
    sample
        .iter()
        .map(|&row| Query {
            vector: vectors[row as usize],
            leave_out: Some(row),
        })
        .collect()
}

/// Per query: every row but its `leave_out` within its tenth-smallest
/// distance (ties included), ascending.
pub(crate) fn exact_neighbours_of(
    vectors: &dyn Rows,
    metric: Metric,
    queries: &[Query],
    workers: usize,
    interrupt: &dyn Fn(),
) -> Vec<Vec<u32>> {
    let mut pass = ExactPass::new(metric, queries, workers);
    vectors.for_each_batch(TRUTH_ROUND_ROWS, &mut |batch| {
        pass.feed(batch);
        interrupt();
    });
    pass.finish()
}

/// [`exact_neighbours_of`] over rows fed in batches, numbered in the
/// order fed, so a build can stream them instead of holding them
/// all. Any batching gives the same answer: [`Nearest`] keeps the
/// top rows by a total order.
pub(crate) struct ExactPass<'a> {
    metric: Metric,
    queries: &'a [Query<'a>],
    workers: usize,
    total: Vec<Nearest>,
    next_row: u32,
}

impl<'a> ExactPass<'a> {
    pub(crate) fn new(
        metric: Metric,
        queries: &'a [Query<'a>],
        workers: usize,
    ) -> Self {
        Self {
            metric,
            queries,
            workers,
            total: vec![Nearest::default(); queries.len()],
            next_row: 0,
        }
    }

    pub(crate) fn feed(
        &mut self,
        batch: &[&[f32]],
    ) {
        let (metric, queries, first) =
            (self.metric, self.queries, self.next_row as usize);
        let scan = |rows: std::ops::Range<usize>| -> Vec<Nearest> {
            let mut local = vec![Nearest::default(); queries.len()];
            for i in rows {
                let (v, row) = (batch[i], (first + i) as u32);
                for (nearest, query) in local.iter_mut().zip(queries)
                {
                    if query.leave_out != Some(row) {
                        nearest.offer(
                            exact_distance(metric, query.vector, v),
                            row,
                        );
                    }
                }
            }
            local
        };
        let len = batch.len();
        let parts: Vec<Vec<Nearest>> = if self.workers <= 1 {
            vec![scan(0..len)]
        } else {
            let share = len.div_ceil(self.workers).max(1);
            thread::scope(|scope| {
                let handles: Vec<_> = (0..len)
                    .step_by(share)
                    .map(|from| {
                        let scan = &scan;
                        scope.spawn(move || {
                            scan(from..(from + share).min(len))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().expect(
                            "pg_cubelet: calibration worker panicked",
                        )
                    })
                    .collect()
            })
        };
        for part in &parts {
            for (all, one) in self.total.iter_mut().zip(part) {
                all.merge(one);
            }
        }
        self.next_row += len as u32;
    }

    pub(crate) fn finish(self) -> Vec<Vec<u32>> {
        self.total.iter().map(Nearest::neighbours).collect()
    }
}

/// What a scan reads, regrouped by list: the build's per-row arrays
/// in list order, and the rotated centroids, computed once per list
/// when a query first reaches it.
struct Engine<'a> {
    built: &'a Built<'a>,
    rotation: Rotation,
    words_per_code: usize,
    list_start: Vec<usize>,
    rows: Vec<u32>,
    words: Vec<u64>,
    dot: Vec<f32>,
    rnorm: Vec<f32>,
    rc: Vec<f32>,
    rotated_centroids: Vec<OnceLock<Box<[f32]>>>,
}

impl<'a> Engine<'a> {
    fn new(built: &'a Built<'a>) -> Engine<'a> {
        let rotation = Rotation::new(built.seed, built.dim);
        let words_per_code = rotation.padded() / 64;
        let total: usize = built.lists.iter().map(Vec::len).sum();
        let mut engine = Engine {
            built,
            words_per_code,
            list_start: Vec::with_capacity(built.lists.len() + 1),
            rows: Vec::with_capacity(total),
            words: Vec::with_capacity(total * words_per_code),
            dot: Vec::with_capacity(total),
            rnorm: Vec::with_capacity(total),
            rc: Vec::with_capacity(total),
            rotated_centroids: built
                .centroids
                .iter()
                .map(|_| OnceLock::new())
                .collect(),
            rotation,
        };
        let code_bytes = words_per_code * 8;
        for list in built.lists {
            engine.list_start.push(engine.rows.len());
            for &row in list {
                let at = row as usize;
                engine.rows.push(row);
                let code = &built.codes
                    [at * code_bytes..(at + 1) * code_bytes];
                engine.words.extend(
                    code.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|w| u64::from_le_bytes(*w)),
                );
                engine.dot.push(built.dot[at]);
                engine.rnorm.push(built.rnorm[at]);
                engine.rc.push(built.rc[at]);
            }
        }
        engine.list_start.push(engine.rows.len());
        engine
    }

    fn rotated_centroid(
        &self,
        list: usize,
    ) -> &[f32] {
        self.rotated_centroids[list].get_or_init(|| {
            self.rotation
                .apply(&self.built.centroids[list])
                .into_boxed_slice()
        })
    }
}

/// One sample query's scan, resumable across probe counts.
struct QueryScan {
    leave_out: Option<u32>,
    scorer: Scorer,
    ranked: Vec<u32>,
    consumed: usize,
    best: Vec<(f32, u32)>,
    truth: Vec<u32>,
}

/// Pools beyond this are scored as this one: a pool that size
/// rescores most of what is probed.
const MAX_TRACKED_POOL: usize = 20_000;

struct Mark {
    consumed: usize,
    best: Vec<(f32, u32)>,
}

impl QueryScan {
    fn new(
        engine: &Engine,
        query: Query,
        truth: Vec<u32>,
    ) -> QueryScan {
        let built = engine.built;
        let mut ranked: Vec<(u32, f32)> = (0..built.centroids.len())
            .filter(|&l| {
                engine.list_start[l] < engine.list_start[l + 1]
            })
            .map(|l| {
                (
                    l as u32,
                    exact_distance(
                        built.metric,
                        query.vector,
                        &built.centroids[l],
                    ),
                )
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        QueryScan {
            leave_out: query.leave_out,
            scorer: Scorer::build(
                built.metric,
                built.seed,
                built.kernel,
                &engine.rotation,
                query.vector,
            ),
            ranked: ranked.into_iter().map(|(l, _)| l).collect(),
            consumed: 0,
            best: Vec::new(),
            truth,
        }
    }

    fn mark(&self) -> Mark {
        Mark {
            consumed: self.consumed,
            best: self.best.clone(),
        }
    }

    fn rewind(
        &mut self,
        mark: &Mark,
    ) {
        self.consumed = mark.consumed;
        self.best.clone_from(&mark.best);
    }

    fn prune(
        &mut self,
        keep: usize,
    ) {
        if self.best.len() > keep {
            self.best.select_nth_unstable_by(keep - 1, |a, b| {
                order(*a, *b)
            });
            self.best.truncate(keep);
        }
    }

    /// Scans lists up to `nprobe`, then counts the true neighbours
    /// among the best `pool` candidates for every pool.
    fn hits(
        &mut self,
        engine: &Engine,
        nprobe: usize,
        pools: &[u32],
        keep: usize,
    ) -> Vec<u8> {
        let built = engine.built;
        let upto = nprobe.min(self.ranked.len());
        while self.consumed < upto {
            let list = self.ranked[self.consumed] as usize;
            self.scorer.prepare(
                list as u32,
                &built.centroids[list],
                engine.rotated_centroid(list),
            );
            let words = engine.words_per_code;
            for slot in
                engine.list_start[list]..engine.list_start[list + 1]
            {
                let row = engine.rows[slot];
                if Some(row) == self.leave_out {
                    continue;
                }
                let code =
                    &engine.words[slot * words..(slot + 1) * words];
                let key = self.scorer.key(
                    code,
                    engine.dot[slot],
                    engine.rnorm[slot],
                    engine.rc[slot],
                );
                self.best.push((key, row));
                if self.best.len() >= 2 * keep {
                    self.prune(keep);
                }
            }
            self.consumed += 1;
        }
        self.prune(keep);
        self.best.sort_by(|a, b| order(*a, *b));
        pools
            .iter()
            .map(|&pool| {
                let pool = (pool as usize).min(self.best.len());
                let found = self.best[..pool]
                    .iter()
                    .filter(|(_, r)| {
                        self.truth.binary_search(r).is_ok()
                    })
                    .count();
                found.min(TOP_K) as u8
            })
            .collect()
    }
}

fn evaluate_level(
    engine: &Engine,
    scans: &mut [QueryScan],
    nprobe: usize,
    pools: &[u32],
    keep: usize,
    workers: usize,
) -> Vec<Stats> {
    let run = |chunk: &mut [QueryScan]| -> Vec<Vec<u8>> {
        chunk
            .iter_mut()
            .map(|q| q.hits(engine, nprobe, pools, keep))
            .collect()
    };
    let per_query: Vec<Vec<u8>> = if workers <= 1 {
        run(scans)
    } else {
        let share = scans.len().div_ceil(workers).max(1);
        thread::scope(|scope| {
            let handles: Vec<_> = scans
                .chunks_mut(share)
                .map(|chunk| scope.spawn(|| run(chunk)))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| {
                    h.join().expect(
                        "pg_cubelet: calibration worker panicked",
                    )
                })
                .collect()
        })
    };
    (0..pools.len())
        .map(|p| {
            Stats::of_hits(
                &per_query.iter().map(|h| h[p]).collect::<Vec<u8>>(),
            )
        })
        .collect()
}

/// The sample's scans, level by level. A scan only moves forward, so
/// every query's state after each level is kept: a probe count
/// between two levels restarts from the lower one.
struct Sweep<'a> {
    engine: &'a Engine<'a>,
    scans: Vec<QueryScan>,
    after: Vec<Vec<Mark>>,
    levels: Vec<u32>,
    pools: Vec<u32>,
    keep: usize,
    workers: usize,
}

impl Sweep<'_> {
    fn level(
        &mut self,
        i: usize,
    ) -> Vec<Stats> {
        let stats = evaluate_level(
            self.engine,
            &mut self.scans,
            self.levels[i] as usize,
            &self.pools,
            self.keep,
            self.workers,
        );
        self.after
            .push(self.scans.iter().map(QueryScan::mark).collect());
        stats
    }

    /// `nprobe` lists for one pool, restarted from the state after
    /// level `below`.
    fn probe(
        &mut self,
        below: usize,
        nprobe: u32,
        pool: u32,
    ) -> Stats {
        for (scan, mark) in
            self.scans.iter_mut().zip(&self.after[below])
        {
            scan.rewind(mark);
        }
        let stats = evaluate_level(
            self.engine,
            &mut self.scans,
            nprobe as usize,
            &[pool],
            self.keep,
            self.workers,
        );
        stats[0]
    }
}

/// `None` below [`MIN_ROWS`]. `vectors` are the rows `built` was
/// made from; `interrupt` runs between phases on the calling thread.
/// `exact`: the exact rows of a rounded held copy, which the queries
/// and the truth are read from ([`rescored_neighbours`]); `None`
/// when `vectors` are the exact rows.
pub(crate) fn calibrate(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    interrupt: &dyn Fn(),
    mut exact: Option<&mut Exact>,
) -> Option<Outcome> {
    let rows = vectors.len();
    if rows < MIN_ROWS || built.centroids.is_empty() {
        return None;
    }
    let sample = sample_rows(rows, sample_size(rows), built.seed);
    let held: Vec<(u32, Vec<f32>)> = sample
        .iter()
        .filter_map(|&row| {
            let mut v = Vec::new();
            match exact.as_deref_mut() {
                // A row gone since the build is no query.
                Some(exact) => {
                    exact.rows.read(row, &mut v).then_some(())
                }
                None => {
                    vectors.read(row as usize, &mut v);
                    Some(())
                }
            }
            .map(|()| (row, v))
        })
        .collect();
    let queries: Vec<Query> = held
        .iter()
        .map(|(row, vector)| Query {
            vector,
            leave_out: Some(*row),
        })
        .collect();
    Some(calibrate_queries(
        built, vectors, settings, &queries, interrupt, exact,
    ))
}

/// [`calibrate`] against the user's own `queries` instead of table
/// rows (`calibration_queries`): vectors of the table's dimension,
/// none of them a row, so nothing is left out and the truth is the
/// exact top ten of the whole table. `None` below [`MIN_ROWS`] or
/// without queries.
pub(crate) fn calibrate_on(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    queries: &[&[f32]],
    interrupt: &dyn Fn(),
    exact: Option<&mut Exact>,
) -> Option<Outcome> {
    if vectors.len() < MIN_ROWS
        || built.centroids.is_empty()
        || queries.is_empty()
    {
        return None;
    }
    let queries = external_queries(queries);
    Some(calibrate_queries(
        built, vectors, settings, &queries, interrupt, exact,
    ))
}

/// The user's own queries: no table row behind them, so nothing is
/// left out of any search.
pub(crate) fn external_queries<'a>(
    vectors: &[&'a [f32]]
) -> Vec<Query<'a>> {
    vectors
        .iter()
        .map(|&vector| Query {
            vector,
            leave_out: None,
        })
        .collect()
}

fn calibrate_queries(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    queries: &[Query],
    interrupt: &dyn Fn(),
    exact: Option<&mut Exact>,
) -> Outcome {
    let rows = vectors.len();
    debug_assert_eq!(vectors.dim(), built.dim);
    debug_assert_eq!(
        rows,
        built.lists.iter().map(Vec::len).sum::<usize>()
    );
    let neighbours = match exact {
        Some(exact) => rescored_neighbours(
            vectors,
            built.metric,
            queries,
            settings.workers,
            interrupt,
            exact,
        ),
        None => exact_neighbours_of(
            vectors,
            built.metric,
            queries,
            settings.workers,
            interrupt,
        ),
    };
    let engine = Engine::new(built);
    let scans: Vec<QueryScan> = queries
        .iter()
        .zip(neighbours)
        .map(|(&query, truth)| QueryScan::new(&engine, query, truth))
        .collect();
    let pools: Vec<u32> = match settings.pinned_pool {
        Some(pool) => vec![pool.min(MAX_TRACKED_POOL as u32)],
        None => POOL_GRID.to_vec(),
    };
    let levels = nprobe_levels(built.centroids.len());
    let rows_per_list = rows as f64 / built.centroids.len() as f64;
    let mut sweep = Sweep {
        engine: &engine,
        scans,
        after: Vec::new(),
        keep: pools.iter().copied().max().unwrap_or(0) as usize,
        levels: levels.clone(),
        pools: pools.clone(),
        workers: settings.workers,
    };
    let mut chosen = search(
        &levels,
        &pools,
        rows_per_list,
        Aim::of(settings.target),
        |i| {
            interrupt();
            sweep.level(i)
        },
    );
    let mut refine_probes = 0;
    if let (Some(bar), Some(below)) =
        (chosen.held_to, chosen.level.checked_sub(1))
    {
        let refined = refine(
            levels[below],
            chosen.nprobe,
            chosen.stats,
            bar,
            |nprobe| {
                interrupt();
                sweep.probe(below, nprobe, chosen.pool)
            },
        );
        chosen.nprobe = refined.nprobe;
        chosen.stats = refined.stats;
        refine_probes = refined.evaluations;
    }
    Outcome {
        nprobe: chosen.nprobe,
        pool: chosen.pool,
        recall: chosen.stats.mean(),
        samples: queries.len() as u32,
        reached: chosen.reached,
        levels_scanned: chosen.levels_scanned,
        refine_probes,
    }
}

#[cfg(test)]
mod tests;
