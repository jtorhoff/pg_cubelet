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

use std::{ops::ControlFlow, sync::OnceLock, thread};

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
    /// What the build reports about the truth.
    pub(crate) diagnostics: Diagnostics,
}

/// What a rounded build's calibration met in the table, for its
/// NOTICEs; the same at any worker count, as the choice is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Diagnostics {
    /// Dead rows found among those read (sample rows and
    /// candidates), left out of the truth and the engine: not every
    /// dead row of the table.
    pub(crate) gone: u32,
    /// Why the truth read every row, if it did.
    pub(crate) read_all: Option<ReadAll>,
    /// The queries wanted, of which [`Outcome::samples`] were run:
    /// fewer if too few sample rows were live.
    pub(crate) wanted: u32,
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

/// `count` distinct rows, ascending ([`SplitMix64::distinct`]).
pub(crate) fn sample_rows(
    rows: usize,
    count: usize,
    seed: u64,
) -> Vec<u32> {
    SplitMix64::for_domain(seed, domain::CALIBRATION)
        .distinct(rows, count)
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

/// Rows per read of [`table_neighbours`]: a round's exact vectors.
const TABLE_ROUND_ROWS: usize = 4_096;

/// The table's exact rows, for a build whose held copy is rounded
/// (`precision`): the truth is ranked on them, not on the copy. Row
/// `r` is row `r` of the held copy.
pub(crate) trait ExactRows {
    /// As many as the held copy.
    fn len(&self) -> usize;

    /// Row `row`'s exact vector into `out`; `false` if it is gone
    /// (dead: updated or deleted, not yet vacuumed, which the build
    /// still indexes), `out` then unspecified.
    fn read(
        &mut self,
        row: u32,
        out: &mut Vec<f32>,
    ) -> bool;
}

/// How far the held copy may be from the exact rows: the largest
/// `|x' - x|`, `|x' - x| / |x|` and `|x|` over them (`x'` held, `x`
/// exact), each rounded up, so a bound if every row was observed:
/// `Spool::push` does it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Rounding {
    abs: f32,
    rel: f32,
    norm: f32,
}

impl Rounding {
    /// Takes in row `x`, which reads back from the held copy as
    /// `back`.
    pub(crate) fn observe(
        &mut self,
        x: &[f32],
        back: &[f32],
    ) {
        debug_assert_eq!(x.len(), back.len());
        let square = |a: f64| a * a;
        let err = x
            .iter()
            .zip(back)
            .map(|(&a, &b)| square(f64::from(a) - f64::from(b)))
            .sum::<f64>()
            .sqrt();
        let norm = x
            .iter()
            .map(|&a| square(f64::from(a)))
            .sum::<f64>()
            .sqrt();
        // Up past `as f32`'s rounding.
        let up = |x: f64| (x * (1.0 + 1e-6)) as f32;
        let rel = if norm > 0.0 {
            err / norm
        } else if err > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        self.abs = self.abs.max(up(err));
        self.rel = self.rel.max(up(rel));
        self.norm = self.norm.max(up(norm));
    }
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
            (f64::from(norm(query)) * f64::from(rounding.abs)) as f32
        }
        Metric::Cosine if rounding.rel < 1.0 => rounding.rel.asin(),
        Metric::Cosine => f32::INFINITY,
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32
}

/// Per query, every row that can be in its exact top ten: a held
/// row's distance `d` is within `margin + slack |d|` of the exact
/// one ([`rounding_bound`], plus `f32`'s rounding of both), and a
/// row is out once its distance minus that exceeds the query's
/// cut-off ([`Cut`]). Any batching keeps the same rows: a row is
/// dropped only past a bound that only falls.
struct CandidatePass<'a> {
    metric: Metric,
    queries: &'a [Query<'a>],
    /// Per query, the margin but for the `slack |d|`.
    margin: Vec<f32>,
    workers: usize,
    slack: f32,
    /// Per query; `None` once past the cap: the pass gave up.
    total: Option<Vec<Candidates>>,
    next_row: u32,
    /// The most candidates held across queries: past it the pass
    /// gives up.
    cap: usize,
}

/// A query's cut-off: rows whose lower bound is past it are out.
enum Cut {
    /// `bounds`: the [`TOP_K`] smallest upper bounds, ascending; the
    /// cut is the tenth (the exact tenth of the rows behind them is
    /// within it), or `ceiling` with fewer, and at most `ceiling`:
    /// infinity, or the cut-off reached at a worker's start.
    Upper { bounds: Vec<f32>, ceiling: f32 },
    /// Given: a second round's.
    Fixed(f32),
}

struct Candidates {
    cut: Cut,
    /// `(lower bound, row)` of rows not yet ruled out.
    kept: Vec<(f32, u32)>,
}

impl Candidates {
    fn new(cut: Cut) -> Self {
        Self {
            cut,
            kept: Vec::new(),
        }
    }

    /// A worker's start: no bounds of its own yet, held to this
    /// cut-off.
    fn start(&self) -> Self {
        Self::new(match self.cut {
            Cut::Upper { .. } => Cut::Upper {
                bounds: Vec::new(),
                ceiling: self.tenth(),
            },
            Cut::Fixed(cut) => Cut::Fixed(cut),
        })
    }

    fn tenth(&self) -> f32 {
        match &self.cut {
            Cut::Fixed(cut) => *cut,
            Cut::Upper { bounds, ceiling }
                if bounds.len() < TOP_K =>
            {
                *ceiling
            }
            Cut::Upper { bounds, ceiling } => {
                bounds[TOP_K - 1].min(*ceiling)
            }
        }
    }

    fn offer_upper(
        &mut self,
        hi: f32,
    ) {
        let Cut::Upper { bounds, .. } = &mut self.cut else {
            return;
        };
        if hi.is_nan() {
            return;
        }
        let at = bounds.partition_point(|&u| u <= hi);
        if at < TOP_K {
            bounds.insert(at, hi);
            bounds.truncate(TOP_K);
        }
    }

    /// A row with distance bounds `lo..=hi`.
    fn offer(
        &mut self,
        lo: f32,
        hi: f32,
        row: u32,
    ) {
        self.offer_upper(hi);
        if lo.is_nan() || lo <= self.tenth() {
            self.kept.push((lo, row));
            if self.kept.len() >= 4096
                && self.kept.len().is_power_of_two()
            {
                self.prune();
            }
        }
    }

    /// Drops rows ruled out by the current cut-off; a NaN bound
    /// stays.
    fn prune(&mut self) {
        let tenth = self.tenth();
        self.kept.retain(|&(lo, _)| lo.is_nan() || lo <= tenth);
    }

    /// A worker's candidates, started from this ([`start`]): its
    /// bounds are its own rows', so none counts twice.
    ///
    /// [`start`]: Self::start
    fn merge(
        &mut self,
        other: Candidates,
    ) {
        debug_assert!(match (&self.cut, &other.cut) {
            (Cut::Upper { .. }, Cut::Upper { .. }) => true,
            (Cut::Fixed(a), Cut::Fixed(b)) => a == b,
            _ => false,
        });
        if let Cut::Upper { bounds, .. } = other.cut {
            for hi in bounds {
                self.offer_upper(hi);
            }
        }
        self.kept.extend(other.kept);
        self.prune();
    }
}

impl<'a> CandidatePass<'a> {
    /// Cut-offs from the rows' own bounds, or `fixed` ones, one a
    /// query; at most `cap` candidates across queries, else
    /// [`finish`](Self::finish) gives `None`.
    fn new(
        metric: Metric,
        queries: &'a [Query<'a>],
        rounding: Rounding,
        fixed: Option<&[f32]>,
        dim: usize,
        workers: usize,
        cap: usize,
    ) -> Self {
        debug_assert!(fixed.is_none_or(|f| f.len() == queries.len()));
        // A generous bound on `f32`'s error in both distances:
        // Higham's `gamma_n` of a `dim`-term sum, doubled, relative
        // to the terms' size: `1 + |d|` for L2 and cosine, and for
        // inner product `|q|` times the largest row norm.
        let slack = 4.0 * (dim as f32 + 16.0) * (f32::EPSILON / 2.0);
        let margin = queries
            .iter()
            .map(|q| {
                let terms = match metric {
                    Metric::Ip => {
                        norm(q.vector)
                            * (rounding.norm + rounding.abs)
                    }
                    Metric::L2 | Metric::Cosine => 0.0,
                };
                rounding_bound(metric, q.vector, rounding)
                    + slack * (1.0 + terms)
            })
            .collect();
        let total = (0..queries.len())
            .map(|q| {
                Candidates::new(match fixed {
                    Some(cut) => Cut::Fixed(cut[q]),
                    None => Cut::Upper {
                        bounds: Vec::new(),
                        ceiling: f32::INFINITY,
                    },
                })
            })
            .collect();
        Self {
            metric,
            queries,
            margin,
            workers,
            slack,
            total: Some(total),
            next_row: 0,
            cap,
        }
    }

    /// Whether the bounds are finite: else every row is a candidate.
    fn bounded(&self) -> bool {
        self.margin.iter().all(|m| m.is_finite())
    }

    /// Takes in `batch`, in steps of [`step_rows`](Self::step_rows)
    /// rows; breaks once the candidates held, merged and pruned
    /// after a step, pass the cap. That count is the same at any
    /// worker count, so whether the pass gives up is too; a step
    /// bounds what a worker holds before the merge.
    fn feed(
        &mut self,
        batch: &[&[f32]],
    ) -> ControlFlow<()> {
        let Some(mut total) = self.total.take() else {
            return ControlFlow::Break(());
        };
        let step = self.step_rows();
        for (s, part) in batch.chunks(step).enumerate() {
            let first = self.next_row as usize + s * step;
            let found = self.scan(&total, part, first);
            for (all, one) in total.iter_mut().zip(found) {
                // Each worker's, in row order.
                for c in one {
                    all.merge(c);
                }
            }
            let held: usize =
                total.iter().map(|c| c.kept.len()).sum();
            if held > self.cap {
                return ControlFlow::Break(());
            }
        }
        self.next_row += batch.len() as u32;
        self.total = Some(total);
        ControlFlow::Continue(())
    }

    /// Rows a step of [`feed`](Self::feed): what keeps a worker's
    /// candidates, before the merge, to about the cap.
    fn step_rows(&self) -> usize {
        (self.cap / self.queries.len().max(1)).clamp(1_024, 65_536)
    }

    /// Per query, each worker's candidates of `part` (rows from
    /// `first`), started from `total`, in row order of the workers.
    fn scan(
        &self,
        total: &[Candidates],
        part: &[&[f32]],
        first: usize,
    ) -> Vec<Vec<Candidates>> {
        let (metric, queries, margin, slack) =
            (self.metric, self.queries, &self.margin, self.slack);
        let scan = |rows: std::ops::Range<usize>| -> Vec<Candidates> {
            let mut local: Vec<Candidates> =
                total.iter().map(Candidates::start).collect();
            for i in rows {
                let (v, row) = (part[i], (first + i) as u32);
                for ((c, query), &m) in
                    local.iter_mut().zip(queries).zip(margin)
                {
                    if query.leave_out == Some(row) {
                        continue;
                    }
                    let d = exact_distance(metric, query.vector, v);
                    let m = m + slack * d.abs();
                    c.offer(d - m, d + m, row);
                }
            }
            for c in &mut local {
                c.prune();
            }
            local
        };
        let len = part.len();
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
        // Per query, then per worker.
        let mut by_query: Vec<Vec<Candidates>> =
            total.iter().map(|_| Vec::new()).collect();
        for part in parts {
            for (q, c) in part.into_iter().enumerate() {
                by_query[q].push(c);
            }
        }
        by_query
    }

    /// Each query's cut-off and candidate rows, ascending; `None`
    /// past the cap.
    fn finish(self) -> Option<Vec<(f32, Vec<u32>)>> {
        self.total.map(|total| {
            total
                .into_iter()
                .map(|c| {
                    let tenth = c.tenth();
                    let mut rows: Vec<u32> =
                        c.kept.into_iter().map(|(_, r)| r).collect();
                    rows.sort_unstable();
                    (tenth, rows)
                })
                .collect()
        })
    }
}

/// A round of [`rescored_neighbours`]' candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Round {
    First,
    /// For queries whose candidates lost a dead row; a query with
    /// under ten live candidates cuts at infinity, keeping every
    /// row.
    Second,
}

impl std::fmt::Display for Round {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        f.write_str(match self {
            Round::First => "first",
            Round::Second => "second",
        })
    }
}

/// Why [`rescored_neighbours`] read every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadAll {
    /// The candidates passed their cap (`cap`, across queries) in
    /// `round`.
    Crowded { cap: usize, round: Round },
    /// A row's rounding has no bound: every row is a candidate.
    /// Only under cosine, where a nonzero row whose copy rounds to
    /// zero has no angle ([`rounding_bound`]).
    Unbounded,
}

/// The truth, and the rows found gone (ascending): what the engine
/// side leaves out too. `read_all`: why every row was read, if it
/// was.
pub(crate) struct Truth {
    pub(crate) neighbours: Vec<Vec<u32>>,
    pub(crate) gone: Vec<u32>,
    pub(crate) read_all: Option<ReadAll>,
}

/// [`exact_neighbours_of`] for a rounded held copy: candidates from
/// the copy ([`CandidatePass`]), then ranked on the exact rows, each
/// read once a round, in row order. A query with a gone candidate
/// and a tenth exact distance past its cut-off (as when a gone row's
/// upper bound set it) gets a second round, cut at that tenth,
/// which the live tenth is within. Past the candidates' cap (the
/// larger of one per row and 65,536, across queries), or with an
/// unbounded rounding, every row is read instead
/// ([`table_neighbours`]). The same neighbours an exact pass over
/// the rows not gone gives.
fn rescored_neighbours(
    vectors: &dyn Rows,
    metric: Metric,
    queries: &[Query],
    workers: usize,
    interrupt: &dyn Fn(),
    exact: Exact,
) -> Truth {
    debug_assert_eq!(exact.rows.len(), vectors.len());
    let cap = vectors.len().max(1 << 16);
    let pass = |queries: &[Query], fixed: Option<&[f32]>, round| {
        let mut pass = CandidatePass::new(
            metric,
            queries,
            exact.rounding,
            fixed,
            vectors.dim(),
            workers,
            cap,
        );
        if !pass.bounded() {
            return Err(ReadAll::Unbounded);
        }
        vectors.batches_while(TRUTH_ROUND_ROWS, &mut |batch| {
            let on = pass.feed(batch);
            interrupt();
            on
        });
        pass.finish().ok_or(ReadAll::Crowded { cap, round })
    };
    let read_all = |why: ReadAll, rows: &mut dyn ExactRows| {
        let mut truth = table_neighbours(
            vectors.dim(),
            metric,
            queries,
            workers,
            interrupt,
            rows,
        );
        truth.read_all = Some(why);
        truth
    };
    let first = match pass(queries, None, Round::First) {
        Ok(first) => first,
        Err(why) => return read_all(why, exact.rows),
    };
    let mut nearest = vec![Nearest::default(); queries.len()];
    let mut gone = Vec::new();
    let candidates: Vec<Vec<u32>> =
        first.iter().map(|(_, rows)| rows.clone()).collect();
    rank_on_table(
        metric,
        queries,
        &candidates,
        &mut nearest,
        &mut gone,
        interrupt,
        exact.rows,
    );
    // A gone row's upper bound may have set a query's cut-off below
    // the live tenth, ruling out a live row: rerun at the tenth
    // exact distance found, which the live tenth is within.
    let redo: Vec<usize> = (0..queries.len())
        .filter(|&q| {
            let cut = first[q].0;
            let lost = first[q]
                .1
                .iter()
                .any(|r| gone.binary_search(r).is_ok());
            lost && {
                let d = tenth_distance(&nearest[q]);
                d.is_nan() || d > cut
            }
        })
        .collect();
    if !redo.is_empty() {
        let again: Vec<Query> =
            redo.iter().map(|&q| queries[q]).collect();
        let cuts: Vec<f32> = redo
            .iter()
            .map(|&q| tenth_distance(&nearest[q]))
            .map(|d| {
                if d.is_nan() {
                    f32::INFINITY
                } else {
                    d
                }
            })
            .collect();
        let second = match pass(&again, Some(&cuts), Round::Second) {
            Ok(second) => second,
            Err(why) => return read_all(why, exact.rows),
        };
        // Only rows not read for the query yet, nor known gone.
        let fresh: Vec<Vec<u32>> = second
            .into_iter()
            .zip(&redo)
            .map(|((_, rows), &q)| {
                rows.into_iter()
                    .filter(|r| {
                        first[q].1.binary_search(r).is_err()
                            && gone.binary_search(r).is_err()
                    })
                    .collect()
            })
            .collect();
        let mut again_nearest: Vec<Nearest> =
            redo.iter().map(|&q| nearest[q].clone()).collect();
        rank_on_table(
            metric,
            &again,
            &fresh,
            &mut again_nearest,
            &mut gone,
            interrupt,
            exact.rows,
        );
        for (&q, n) in redo.iter().zip(again_nearest) {
            nearest[q] = n;
        }
    }
    Truth {
        neighbours: nearest.iter().map(Nearest::neighbours).collect(),
        gone,
        read_all: None,
    }
}

/// The tenth-smallest distance kept, else infinity; NaN as kept.
fn tenth_distance(nearest: &Nearest) -> f32 {
    nearest
        .kept
        .get(TOP_K - 1)
        .map_or(f32::INFINITY, |&(d, _)| d)
}

/// Offers each query's `candidates` (ascending) to its `nearest` at
/// the exact distance, reading each row once, in row order; a row
/// gone goes into `gone`, kept ascending.
fn rank_on_table(
    metric: Metric,
    queries: &[Query],
    candidates: &[Vec<u32>],
    nearest: &mut [Nearest],
    gone: &mut Vec<u32>,
    interrupt: &dyn Fn(),
    rows: &mut dyn ExactRows,
) {
    debug_assert!(gone.is_sorted());
    let mut pairs: Vec<(u32, u32)> = candidates
        .iter()
        .enumerate()
        .flat_map(|(q, rows)| {
            rows.iter().map(move |&r| (r, q as u32))
        })
        .collect();
    pairs.sort_unstable();
    let mut v = Vec::new();
    for (i, group) in pairs.chunk_by(|a, b| a.0 == b.0).enumerate() {
        let row = group[0].0;
        if i % 4096 == 4095 {
            interrupt();
        }
        if !rows.read(row, &mut v) {
            if let Err(at) = gone.binary_search(&row) {
                gone.insert(at, row);
            }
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
}

/// [`exact_neighbours_of`] over every exact row, read in rounds of
/// [`TABLE_ROUND_ROWS`]: [`rescored_neighbours`]'s fallback.
fn table_neighbours(
    dim: usize,
    metric: Metric,
    queries: &[Query],
    workers: usize,
    interrupt: &dyn Fn(),
    rows: &mut dyn ExactRows,
) -> Truth {
    let mut pass = ExactPass::new(metric, queries, workers);
    let mut gone = Vec::new();
    let mut flat = Vec::with_capacity(TABLE_ROUND_ROWS * dim);
    let mut ids = Vec::with_capacity(TABLE_ROUND_ROWS);
    let mut v = Vec::new();
    let n = rows.len() as u32;
    for start in (0..n).step_by(TABLE_ROUND_ROWS) {
        flat.clear();
        ids.clear();
        for row in start..(start + TABLE_ROUND_ROWS as u32).min(n) {
            if rows.read(row, &mut v) {
                flat.extend_from_slice(&v);
                ids.push(row);
            } else {
                gone.push(row);
            }
        }
        let batch: Vec<&[f32]> = flat.chunks_exact(dim).collect();
        pass.feed_ids(&batch, &ids);
        interrupt();
    }
    debug_assert!(gone.is_sorted());
    Truth {
        neighbours: pass.finish(),
        gone,
        read_all: None,
    }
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
        let first = self.next_row;
        let ids: Vec<u32> =
            (first..first + batch.len() as u32).collect();
        self.feed_ids(batch, &ids);
    }

    /// [`feed`](Self::feed) of rows numbered `ids`, ascending past
    /// every row fed before.
    fn feed_ids(
        &mut self,
        batch: &[&[f32]],
        ids: &[u32],
    ) {
        debug_assert_eq!(batch.len(), ids.len());
        debug_assert!(
            ids.is_sorted()
                && ids.first().is_none_or(|&f| f >= self.next_row)
        );
        let (metric, queries) = (self.metric, self.queries);
        let scan = |rows: std::ops::Range<usize>| -> Vec<Nearest> {
            let mut local = vec![Nearest::default(); queries.len()];
            for i in rows {
                let (v, row) = (batch[i], ids[i]);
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
        if let Some(&last) = ids.last() {
            self.next_row = last + 1;
        }
    }

    pub(crate) fn finish(self) -> Vec<Vec<u32>> {
        self.total.iter().map(Nearest::neighbours).collect()
    }
}

/// What a scan reads, regrouped by list: the build's per-row arrays
/// in list order, but for rows found gone, and the rotated
/// centroids, computed once per list when a query first reaches it.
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
    /// `gone` ascending.
    fn new(
        built: &'a Built<'a>,
        gone: &[u32],
    ) -> Engine<'a> {
        debug_assert!(gone.is_sorted());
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
                if gone.binary_search(&row).is_ok() {
                    continue;
                }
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
        // As `Directory::ranked` for a scan, but for a cosine's last
        // bits: only lists all but tied can swap.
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

/// Why a build was not calibrated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skipped {
    /// Fewer than [`MIN_ROWS`] rows, no lists, or no queries: nothing
    /// to calibrate on.
    Small,
    /// Fewer than [`MIN_SAMPLES`] sample rows live in the table, of
    /// `tried` drawn: the rest are dead (updated or deleted, not yet
    /// vacuumed), which the build still indexes.
    Dead { live: usize, tried: usize },
}

/// [`SAMPLE_REDRAWS`] times `want` rows (all of them, if fewer), in
/// a seeded random order: any prefix is a uniform sample.
fn redraw_order(
    rows: usize,
    want: usize,
    seed: u64,
) -> Vec<u32> {
    let mut order = sample_rows(rows, want * SAMPLE_REDRAWS, seed);
    SplitMix64::for_domain(seed, domain::REDRAWS).shuffle(&mut order);
    order
}

/// [`draw_live`]'s sample: at least [`MIN_SAMPLES`] live rows.
struct LiveSample {
    /// Up to `want` live rows and their exact vectors, first found
    /// first.
    held: Vec<(u32, Vec<f32>)>,
    /// The dead rows tried, ascending.
    gone: Vec<u32>,
}

/// The first `want` live rows of [`redraw_order`], read from `exact`;
/// [`Skipped::Dead`] with fewer than [`MIN_SAMPLES`].
fn draw_live(
    rows: usize,
    want: usize,
    seed: u64,
    exact: &mut dyn ExactRows,
    interrupt: &dyn Fn(),
) -> Result<LiveSample, Skipped> {
    let mut held = Vec::with_capacity(want);
    let mut gone = Vec::new();
    for (tried, row) in
        redraw_order(rows, want, seed).into_iter().enumerate()
    {
        if held.len() == want {
            break;
        }
        if (tried + 1) % SAMPLE_INTERRUPT_ROWS == 0 {
            interrupt();
        }
        let mut v = Vec::new();
        if exact.read(row, &mut v) {
            held.push((row, v));
        } else {
            gone.push(row);
        }
    }
    if held.len() < MIN_SAMPLES {
        return Err(Skipped::Dead {
            live: held.len(),
            tried: held.len() + gone.len(),
        });
    }
    gone.sort_unstable();
    Ok(LiveSample { held, gone })
}

/// Rows a rounded build may try for live sample rows: this many
/// times the sample.
pub(crate) const SAMPLE_REDRAWS: usize = 16;

/// Rows tried between interrupt checks while drawing the sample.
const SAMPLE_INTERRUPT_ROWS: usize = 256;

/// [`Skipped`] below [`MIN_ROWS`], or with fewer than [`MIN_SAMPLES`]
/// live sample rows. `vectors` are the rows `built` was made from;
/// `interrupt` runs between phases, on the calling thread. `exact`:
/// the exact rows of a rounded held copy, which the queries and the
/// truth are read from ([`rescored_neighbours`]); `None` when
/// `vectors` are the exact rows. With `exact`, a sample row dead in
/// the table is no query: rows are tried in a seeded random order of
/// [`SAMPLE_REDRAWS`] times the sample, so the sample is a uniform
/// one of the live rows (not the f32 build's rows); `interrupt` also
/// runs during that draw.
pub(crate) fn calibrate(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    interrupt: &dyn Fn(),
    mut exact: Option<Exact>,
) -> Result<Outcome, Skipped> {
    let rows = vectors.len();
    if rows < MIN_ROWS || built.centroids.is_empty() {
        return Err(Skipped::Small);
    }
    let want = sample_size(rows);
    let LiveSample { held, gone } = match exact.as_mut() {
        None => LiveSample {
            held: sample_rows(rows, want, built.seed)
                .into_iter()
                .map(|row| {
                    let mut v = Vec::new();
                    vectors.read(row as usize, &mut v);
                    (row, v)
                })
                .collect(),
            gone: Vec::new(),
        },
        Some(exact) => {
            draw_live(rows, want, built.seed, exact.rows, interrupt)?
        }
    };
    let queries: Vec<Query> = held
        .iter()
        .map(|(row, vector)| Query {
            vector,
            leave_out: Some(*row),
        })
        .collect();
    let drawn = DrawnQueries {
        queries: &queries,
        wanted: want as u32,
        gone,
    };
    Ok(calibrate_queries(
        built, vectors, settings, drawn, interrupt, exact,
    ))
}

/// [`calibrate`] against the user's own `queries` instead of table
/// rows (`calibration_queries`): vectors of the table's dimension,
/// none of them a row, so nothing is left out and the truth is the
/// exact top ten of the whole table (but for rows found gone, with
/// `exact`). [`Skipped`] below [`MIN_ROWS`] or without queries.
pub(crate) fn calibrate_on(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    queries: &[&[f32]],
    interrupt: &dyn Fn(),
    exact: Option<Exact>,
) -> Result<Outcome, Skipped> {
    if vectors.len() < MIN_ROWS
        || built.centroids.is_empty()
        || queries.is_empty()
    {
        return Err(Skipped::Small);
    }
    let queries = external_queries(queries);
    let drawn = DrawnQueries {
        queries: &queries,
        wanted: queries.len() as u32,
        gone: Vec::new(),
    };
    Ok(calibrate_queries(
        built, vectors, settings, drawn, interrupt, exact,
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

/// What [`calibrate_queries`] runs, and how it was drawn.
struct DrawnQueries<'a> {
    queries: &'a [Query<'a>],
    /// How many were wanted ([`Diagnostics::wanted`]).
    wanted: u32,
    /// Rows found gone while drawing them, ascending.
    gone: Vec<u32>,
}

fn calibrate_queries(
    built: &Built,
    vectors: &dyn Rows,
    settings: &Settings,
    drawn: DrawnQueries,
    interrupt: &dyn Fn(),
    exact: Option<Exact>,
) -> Outcome {
    let DrawnQueries {
        queries,
        wanted,
        mut gone,
    } = drawn;
    let rows = vectors.len();
    debug_assert_eq!(vectors.dim(), built.dim);
    debug_assert_eq!(
        rows,
        built.lists.iter().map(Vec::len).sum::<usize>()
    );
    let truth = match exact {
        Some(exact) => rescored_neighbours(
            vectors,
            built.metric,
            queries,
            settings.workers,
            interrupt,
            exact,
        ),
        None => Truth {
            neighbours: exact_neighbours_of(
                vectors,
                built.metric,
                queries,
                settings.workers,
                interrupt,
            ),
            gone: Vec::new(),
            read_all: None,
        },
    };
    gone.extend(truth.gone);
    gone.sort_unstable();
    gone.dedup();
    let read_all = truth.read_all;
    let engine = Engine::new(built, &gone);
    let scans: Vec<QueryScan> = queries
        .iter()
        .zip(truth.neighbours)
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
        diagnostics: Diagnostics {
            gone: gone.len() as u32,
            read_all,
            wanted,
        },
    }
}

#[cfg(test)]
mod tests;
