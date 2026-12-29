//! Build-time calibration of a clustered index's default probe count
//! and rescore pool.
//!
//! The build searches the `(nprobe, pool)` grid for the cheapest pair
//! whose recall@10 reaches `target_recall`. Sample rows stand in for
//! queries and are left out of their own search (a row is neither its
//! own neighbour nor a candidate). Their exact neighbours are the
//! scan's exact top ten over the live rows ([`ExactPass`]); the
//! candidates are read from the list pages the build wrote, dead rows
//! included, as a scan reads them. Each (query, list) pair is scored
//! once with the scan's `Scorer`, and counting the candidates before
//! each neighbour serves every pool, because the rescore is exact. A
//! pair must reach the target plus [`CALIB_OFFSET`], and the winner's
//! probe count is then bisected toward the grid value below it.
//! Counts stay integers until the last comparison, so the result is
//! the same for any worker count.

#![forbid(unsafe_code)]

use std::thread;

use super::{
    blockscan::{nan_last, page_keys},
    cache::{nearest_first, ranked_groups},
    groups::Grouping,
    kernel::Kernel,
    metapage::Format,
    metric::{Metric, exact_distance},
    pages::{Geometry, ListPage, Packed},
    rng::{SplitMix64, domain},
    rotation::Rotation,
    scorer::Scorer,
};

mod screen;

use screen::Screen;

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
/// 1.6 s with 4 workers at 768-d (M1).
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
    a: (f32, Tid),
    b: (f32, Tid),
) -> std::cmp::Ordering {
    nan_last(a.0, b.0).then(a.1.cmp(&b.1))
}

/// The [`TRUTH_KEPT`] nearest rows seen so far, ascending, with
/// their lists.
#[derive(Clone, Default)]
struct Nearest {
    kept: Vec<(f32, Tid, u32)>,
}

impl Nearest {
    fn offer(
        &mut self,
        dist: f32,
        tid: Tid,
        list: u32,
    ) {
        let key = (dist, tid);
        if self.kept.len() == TRUTH_KEPT
            && order(
                key,
                (
                    self.kept[TRUTH_KEPT - 1].0,
                    self.kept[TRUTH_KEPT - 1].1,
                ),
            )
            .is_ge()
        {
            return;
        }
        let at = self
            .kept
            .partition_point(|&(d, t, _)| order((d, t), key).is_lt());
        self.kept.insert(at, (dist, tid, list));
        self.kept.truncate(TRUTH_KEPT);
    }

    fn merge(
        &mut self,
        other: &Nearest,
    ) {
        for &(dist, tid, list) in &other.kept {
            self.offer(dist, tid, list);
        }
    }

    /// The tenth distance so far: a row beyond it is no neighbour.
    fn reach(&self) -> f32 {
        self.kept.get(TOP_K - 1).map_or(f32::INFINITY, |k| k.0)
    }

    /// Every kept row within the tenth distance, ascending by TID.
    fn neighbours(&self) -> Vec<Neighbour> {
        let Some(&(tenth, ..)) =
            self.kept.get(TOP_K - 1).or(self.kept.last())
        else {
            return Vec::new();
        };
        let mut rows: Vec<Neighbour> = self
            .kept
            .iter()
            .filter(|&&(d, ..)| nan_last(d, tenth).is_le())
            .map(|&(_, tid, list)| Neighbour { tid, list })
            .collect();
        rows.sort_unstable_by_key(|n| n.tid);

        rows
    }
}

/// A heap row's `(block, offset)`: how calibration names a row.
pub(crate) type Tid = (u32, u16);

/// A calibration query; `leave_out` is the row it copies, left out
/// of its search as neighbour and as candidate.
#[derive(Clone, Copy)]
pub(crate) struct Query<'a> {
    pub(crate) vector: &'a [f32],
    pub(crate) leave_out: Option<Tid>,
}

/// A true neighbour: its row and its list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Neighbour {
    pub(crate) tid: Tid,
    pub(crate) list: u32,
}

/// Per query, every live row but its `leave_out` within its
/// tenth-smallest distance (ties included), from rows fed in any
/// order and batching: [`Nearest`] keeps the top rows by a total
/// order. A pair's exact distance is taken only where its bound
/// ([`Screen::bounds`]) is within the tenth so far.
pub(crate) struct ExactPass<'a> {
    metric: Metric,
    queries: &'a [Query<'a>],
    screen: Screen<'a>,
    workers: usize,
    total: Vec<Nearest>,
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
            screen: Screen::new(metric, queries),
            workers,
            total: vec![Nearest::default(); queries.len()],
        }
    }

    /// Live rows `batch`, with their `(tid, list)`.
    pub(crate) fn feed(
        &mut self,
        batch: &[&[f32]],
        rows: &[(Tid, u32)],
    ) {
        // internal: the build feeds a row per vector.
        assert_eq!(
            batch.len(),
            rows.len(),
            "pg_cubelet: the exact pass got rows without vectors"
        );
        if self.queries.is_empty() || batch.is_empty() {
            return;
        }
        let (metric, queries) = (self.metric, self.queries);
        let screen = &self.screen;
        // From the batches before, so that a share need not find
        // its own near rows first.
        let reach: Vec<f32> = self
            .total
            .iter()
            .map(|nearest| screen.key(nearest.reach()))
            .collect();
        let scan = |at: std::ops::Range<usize>| -> Vec<Nearest> {
            let mut local = vec![Nearest::default(); queries.len()];
            let mut reach = reach.clone();
            let (batch, rows) = (&batch[at.clone()], &rows[at]);
            screen.bounds(batch, |i, bounds| {
                let (v, (tid, list)) = (batch[i], rows[i]);
                for (q, query) in queries.iter().enumerate() {
                    if bounds[q] > reach[q]
                        || query.leave_out == Some(tid)
                    {
                        continue;
                    }
                    #[cfg(test)]
                    tests::RANKED.set(tests::RANKED.get() + 1);
                    local[q].offer(
                        exact_distance(metric, query.vector, v),
                        tid,
                        list,
                    );
                    // `min` passes over a NaN.
                    reach[q] =
                        reach[q].min(screen.key(local[q].reach()));
                }
            });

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
    }

    pub(crate) fn finish(self) -> Vec<Vec<Neighbour>> {
        self.total.iter().map(Nearest::neighbours).collect()
    }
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

/// Where calibration reads the lists: the index as the build wrote
/// it, or pages made in memory (tests). Called on the calling thread.
pub(crate) trait ListPages {
    /// Pages of list `list`.
    fn count(
        &self,
        list: u32,
    ) -> u32;

    /// Appends the contents of page `page` of list `list` to `out`.
    fn read(
        &self,
        list: u32,
        page: u32,
        out: &mut Vec<u8>,
    );

    /// Raises for list `list`, at `page` if known: its pages came
    /// back other than the build wrote them (unreadable, or with rows
    /// missing).
    fn corrupt(
        &self,
        list: u32,
        page: Option<u32>,
        problem: &str,
    ) -> !;
}

/// A page read: its list, its place there and its bytes.
type ReadPage = (u32, u32, std::ops::Range<usize>);

/// Pools beyond this are scored as this one: a pool that size
/// rescores most of what is probed.
const MAX_TRACKED_POOL: usize = 20_000;

/// Bytes of pages scored at once: `interrupt` runs between rounds.
const ROUND_BYTES: usize = 16 << 20;

/// Bytes [`Sweep::scan_to`] counts in at once: the pairs and
/// [`QueryState::before`] of the places it scans together.
const SPAN_BYTES: usize = 64 << 20;

/// A (list, query, place in the query's ranking) to scan.
type Pair = (u32, usize, usize);

/// Places scanned together in `bytes`, for `queries` queries with
/// `neighbours` true neighbours among them: at least one.
fn places_at_once(
    queries: usize,
    neighbours: usize,
    bytes: usize,
) -> usize {
    let place =
        queries * size_of::<Pair>() + neighbours * size_of::<u32>();

    (bytes / place.max(1)).max(1)
}

/// A true neighbour as its query's scan keys it.
struct Truth {
    tid: Tid,
    key: f32,
    /// Its list's place in the query's ranking.
    position: u32,
}

/// One sample query's scan. A true neighbour is a hit at `(nprobe,
/// pool)` iff its list is among the first `nprobe` and fewer than
/// `pool` candidates of those lists precede it by [`order`]: the
/// top `pool` by `(key, row)`, counted, so every pool is exact and
/// each (query, list) pair is scored once.
struct QueryState {
    leave_out: Option<Tid>,
    scorer: Scorer,
    /// The lists with entries, in a scan's order ([`Built::ranked`]).
    ranked: Vec<u32>,
    /// Neighbours being keyed (first pass).
    pending: Vec<(Neighbour, Option<f32>)>,
    /// Neighbours keyed, ascending by `order((key, tid))`.
    truth: Vec<Truth>,
    /// The pools searched.
    pools: Vec<u32>,
    /// Row `p - span`, entry `j`: the candidates of the list at
    /// place `p` that precede `truth[j]` and no earlier neighbour,
    /// for the places being scanned.
    before: Vec<u32>,
    span: usize,
    /// Entry `j`: the candidates of the places scanned that precede
    /// `truth[j]`.
    run: Vec<u32>,
    /// Entry `j * pools + k`: the first place at which `pools[k]`
    /// candidates precede `truth[j]`, `u32::MAX` while none has.
    /// Memory in the neighbours and pools, not the lists.
    reach: Vec<u32>,
    scanned: usize,
}

impl QueryState {
    /// First pass: the keys of this list's neighbours on `page`.
    fn key(
        &mut self,
        list: u32,
        page: &ListPage<'_>,
        keys: &[f32],
    ) {
        for (n, key) in &mut self.pending {
            if n.list == list
                && key.is_none()
                && let Some(i) =
                    (0..page.n).find(|&i| page.tid(i) == n.tid)
            {
                *key = Some(keys[i]);
            }
        }
    }

    /// `truth` from `pending`: with their keys and lists' places,
    /// sorted. Every neighbour is a row the build wrote, in a list
    /// with entries: one not found is a corrupt page, not a miss.
    fn settle(
        &mut self,
        pages: &dyn ListPages,
    ) {
        let ranked = &self.ranked;
        let mut truth: Vec<Truth> = self
            .pending
            .drain(..)
            .map(|(n, key)| {
                // internal: its list holds it, so has entries.
                let position =
                    ranked.iter().position(|&l| l == n.list).expect(
                        "pg_cubelet: a neighbour's list is ranked",
                    );
                Truth {
                    tid: n.tid,
                    key: key.unwrap_or_else(|| {
                        pages.corrupt(
                            n.list,
                            None,
                            "a row the build wrote is missing",
                        )
                    }),
                    position: position as u32,
                }
            })
            .collect();
        truth.sort_by(|a, b| order((a.key, a.tid), (b.key, b.tid)));
        self.run = vec![0; truth.len()];
        self.reach = vec![u32::MAX; truth.len() * self.pools.len()];
        self.truth = truth;
    }

    /// Second pass: counts `page`'s candidates (its list at
    /// `position`) before each neighbour.
    fn count(
        &mut self,
        position: usize,
        page: &ListPage<'_>,
        keys: &[f32],
    ) {
        let t = self.truth.len();
        let Some(last) = self.truth.last().map(|n| (n.key, n.tid))
        else {
            return;
        };
        let at = position - self.span;
        let row = &mut self.before[at * t..(at + 1) * t];

        for (i, &key) in keys.iter().enumerate() {
            let c = (key, page.tid(i));
            if order(c, last).is_gt() || Some(c.1) == self.leave_out {
                continue;
            }
            let j = self.truth.partition_point(|n| {
                !order(c, (n.key, n.tid)).is_lt()
            });
            if let Some(slot) = row.get_mut(j) {
                *slot += 1;
            }
        }
    }

    /// Places `span..to`, counted, into `run` and `reach`.
    fn accumulate(
        &mut self,
        to: usize,
    ) {
        let from = self.span;
        let (t, pools) = (self.truth.len(), self.pools.len());
        for p in from..to {
            let mut prefix = 0;
            for j in 0..t {
                prefix += self.before[(p - from) * t + j];
                self.run[j] += prefix;
                for k in 0..pools {
                    let reach = &mut self.reach[j * pools + k];
                    if *reach == u32::MAX
                        && self.run[j] >= self.pools[k]
                    {
                        *reach = p as u32;
                    }
                }
            }
        }
        self.before.clear();
    }

    /// True neighbours among the best `pool` (one of `pools`) of the
    /// first `nprobe` lists, at most [`TOP_K`].
    fn hits(
        &self,
        nprobe: usize,
        pool: u32,
    ) -> u8 {
        let probed = nprobe.min(self.ranked.len());
        if probed == 0 || self.truth.is_empty() {
            return 0;
        }
        // internal: `stats` scans to `nprobe` first.
        assert!(
            probed <= self.scanned,
            "pg_cubelet: calibration counted lists it did not scan"
        );
        let pools = self.pools.len();
        let k = self
            .pools
            .iter()
            .position(|&p| p == pool)
            // internal: `stats` asks of the pools searched.
            .expect(
                "pg_cubelet: calibration asked of a pool unsearched",
            );
        let found = (0..self.truth.len())
            .filter(|&j| {
                (self.truth[j].position as usize) < probed
                    && self.reach[j * pools + k] as usize >= probed
            })
            .count();

        found.min(TOP_K) as u8
    }
}

/// What the build wrote: its centroids, list sizes and pages.
pub(crate) struct Built<'a> {
    pub(crate) metric: Metric,
    pub(crate) seed: u64,
    pub(crate) kernel: Kernel,
    pub(crate) dim: usize,
    pub(crate) has_filter: bool,
    pub(crate) centroids: &'a [Vec<f32>],
    pub(crate) grouping: &'a Grouping,
    /// Entries per list, dead rows included.
    pub(crate) counts: &'a [u32],
    pub(crate) pages: &'a dyn ListPages,
}

impl Built<'_> {
    /// The non-empty lists as a scan of `query` probes them, by
    /// groups ([`Ranking::ByGroups`]), but for a cosine's last bits:
    /// only lists or groups all but tied can swap.
    fn ranked(
        &self,
        query: &[f32],
    ) -> Vec<u32> {
        let distance =
            |to: &[f32]| exact_distance(self.metric, query, to);
        let centers = self.grouping.centers.iter();
        let first = nearest_first(
            centers.map(|c| distance(c)).enumerate().collect(),
            ranked_groups(),
        );
        let mut later = vec![true; self.grouping.sizes.len()];
        for (group, _) in first {
            later[group] = false;
        }
        let mut ranked: Vec<(bool, f32, u32)> = self
            .grouping
            .lists()
            .zip(later)
            .flat_map(|(lists, later)| lists.map(move |l| (later, l)))
            .filter(|&(_, l)| self.counts[l] > 0)
            .map(|(later, l)| {
                (later, distance(&self.centroids[l]), l as u32)
            })
            .collect();
        ranked.sort_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| nan_last(a.1, b.1))
        });

        ranked.into_iter().map(|(.., list)| list).collect()
    }
}

/// A visit of one (query, list) pair's page: the query, the list,
/// its place in the query's ranking, the page and its keys.
trait Visit:
    Fn(&mut QueryState, u32, usize, &ListPage<'_>, &[f32]) + Sync
{
}

impl<F> Visit for F where
    F: Fn(&mut QueryState, u32, usize, &ListPage<'_>, &[f32]) + Sync
{
}

/// The sample's scans, read list by list from the written pages.
struct Sweep<'a> {
    built: &'a Built<'a>,
    rotation: Rotation,
    geometry: Geometry,
    states: Vec<QueryState>,
    workers: usize,
    /// [`SPAN_BYTES`], or fewer in a test.
    span_bytes: usize,
    /// [`ROUND_BYTES`], or fewer in a test.
    round_bytes: usize,
    interrupt: &'a dyn Fn(),
}

impl<'a> Sweep<'a> {
    fn new(
        built: &'a Built<'a>,
        queries: &[Query],
        truth: Vec<Vec<Neighbour>>,
        pools: &[u32],
        workers: usize,
        round_bytes: usize,
        interrupt: &'a dyn Fn(),
    ) -> Sweep<'a> {
        // internal: the truth is these queries' exact pass.
        assert_eq!(
            queries.len(),
            truth.len(),
            "pg_cubelet: calibration needs a truth per query"
        );
        assert_eq!(
            built.counts.len(),
            built.centroids.len(),
            "pg_cubelet: calibration needs a count per centroid"
        );
        let rotation = Rotation::new(built.seed, built.dim);
        // The pages a build just wrote: this build's format.
        let geometry = Geometry::new(
            Format::CURRENT,
            rotation.padded() / 8,
            built.has_filter,
        );
        let states = queries
            .iter()
            .zip(truth)
            .map(|(query, truth)| QueryState {
                leave_out: query.leave_out,
                scorer: Scorer::build(
                    built.metric,
                    built.seed,
                    built.kernel,
                    &rotation,
                    query.vector,
                ),
                ranked: built.ranked(query.vector),
                pending: truth
                    .into_iter()
                    .map(|n| (n, None))
                    .collect(),
                truth: Vec::new(),
                pools: pools.to_vec(),
                before: Vec::new(),
                span: 0,
                run: Vec::new(),
                reach: Vec::new(),
                scanned: 0,
            })
            .collect();
        let mut sweep = Sweep {
            built,
            rotation,
            geometry,
            states,
            workers,
            span_bytes: SPAN_BYTES,
            round_bytes,
            interrupt,
        };
        let mut pairs: Vec<Pair> = Vec::new();
        for (q, state) in sweep.states.iter().enumerate() {
            let mut lists: Vec<u32> =
                state.pending.iter().map(|(n, _)| n.list).collect();
            lists.sort_unstable();
            lists.dedup();
            pairs.extend(lists.into_iter().map(|l| (l, q, 0)));
        }
        pairs.sort_unstable();
        sweep.rounds(&pairs, &|s, list, _, page, keys| {
            s.key(list, page, keys);
        });
        for state in &mut sweep.states {
            state.settle(built.pages);
        }

        sweep
    }

    /// Scans every query's lists up to `nprobe`, as many places at
    /// once as [`places_at_once`] says: a jump of thousands of lists
    /// takes no more pairs and counts in memory than that.
    fn scan_to(
        &mut self,
        nprobe: usize,
    ) {
        let step = places_at_once(
            self.states.len(),
            self.states.iter().map(|s| s.truth.len()).sum(),
            self.span_bytes,
        );
        // Every query ranks the same lists, so all are as far.
        let Some(first) = self.states.first() else {
            return;
        };
        let to = nprobe.min(first.ranked.len());
        let mut at = first.scanned;

        while at < to {
            at = at.saturating_add(step).min(to);
            self.scan_span(at);
        }
    }

    /// Scans every query's lists from where it is up to `nprobe`.
    fn scan_span(
        &mut self,
        nprobe: usize,
    ) {
        let mut pairs: Vec<Pair> = Vec::new();
        let mut spans = Vec::with_capacity(self.states.len());
        for (q, state) in self.states.iter_mut().enumerate() {
            let upto = nprobe.min(state.ranked.len());
            let from = state.scanned;
            spans.push((from, upto.max(from)));
            state.span = from;
            if upto <= from {
                continue;
            }
            state.before = vec![0; (upto - from) * state.truth.len()];
            pairs.extend(
                (from..upto).map(|p| (state.ranked[p], q, p)),
            );
        }
        pairs.sort_unstable();
        self.rounds(&pairs, &|s, _, p, page, keys| {
            s.count(p, page, keys);
        });

        for (state, (_, to)) in self.states.iter_mut().zip(spans) {
            state.accumulate(to);
            state.scanned = to;
        }
    }

    /// One [`Stats`] per pool at `nprobe`; a smaller `nprobe` than
    /// scanned scans nothing.
    fn stats(
        &mut self,
        nprobe: usize,
        pools: &[u32],
    ) -> Vec<Stats> {
        self.scan_to(nprobe);

        pools
            .iter()
            .map(|&pool| {
                let hits: Vec<u8> = self
                    .states
                    .iter()
                    .map(|s| s.hits(nprobe, pool))
                    .collect();
                Stats::of_hits(&hits)
            })
            .collect()
    }

    /// Reads the pages of each list of `pairs` (ascending), in
    /// rounds of about [`ROUND_BYTES`], and visits every pair of
    /// each round's lists. A long list takes several rounds.
    fn rounds(
        &mut self,
        pairs: &[Pair],
        visit: &impl Visit,
    ) {
        let mut bytes = Vec::new();
        let mut round: Vec<ReadPage> = Vec::new();
        let mut lists: Vec<u32> = pairs.iter().map(|p| p.0).collect();
        lists.dedup();
        for list in lists {
            for page in 0..self.built.pages.count(list) {
                let at = bytes.len();
                self.built.pages.read(list, page, &mut bytes);
                round.push((list, page, at..bytes.len()));
                // Within a list too: one can hold most rows.
                if bytes.len() >= self.round_bytes {
                    self.score(pairs, &round, &bytes, visit);
                    bytes.clear();
                    round.clear();
                    (self.interrupt)();
                }
            }
        }

        if !round.is_empty() {
            self.score(pairs, &round, &bytes, visit);
        }
    }

    /// Visits each pair of `round`'s lists with each of its pages,
    /// queries split among the workers.
    fn score(
        &mut self,
        pairs: &[Pair],
        round: &[ReadPage],
        bytes: &[u8],
        visit: &impl Visit,
    ) {
        let geometry = self.geometry;
        let pages: Vec<(u32, ListPage<'_>)> = round
            .iter()
            .map(|(list, at, range)| {
                let page = ListPage::parse_with(
                    &bytes[range.clone()],
                    &geometry,
                )
                .unwrap_or_else(|problem| {
                    self.built.pages.corrupt(
                        *list,
                        Some(*at),
                        &problem,
                    )
                });
                // Rows lost here would only skew the recall.
                let wrote = (self.built.counts[*list as usize]
                    as usize)
                    .saturating_sub(*at as usize * geometry.capacity)
                    .min(geometry.capacity);
                if page.n != wrote {
                    self.built.pages.corrupt(
                        *list,
                        Some(*at),
                        &format!("{} rows, not {wrote}", page.n),
                    )
                }
                (*list, page)
            })
            .collect();
        let (centroids, rotation) =
            (self.built.centroids, &self.rotation);
        let work = |first: usize, states: &mut [QueryState]| {
            let mut keys = Vec::new();
            let end = first + states.len();
            for run in pages.chunk_by(|a, b| a.0 == b.0) {
                let list = run[0].0;
                let from = pairs.partition_point(|p| p.0 < list);
                let to = pairs.partition_point(|p| p.0 <= list);
                let mine = pairs[from..to]
                    .iter()
                    .filter(|p| (first..end).contains(&p.1));
                let mut ptc: Option<Vec<f32>> = None;
                for &(_, q, position) in mine {
                    // As a scan reads it (`cache::Directory`).
                    let ptc = ptc.get_or_insert_with(|| {
                        let centroid = &centroids[list as usize];

                        Packed::of(&rotation.apply(centroid)).vector()
                    });
                    let state = &mut states[q - first];
                    state.scorer.prepare(
                        list,
                        &centroids[list as usize],
                        ptc,
                    );
                    for (_, page) in run {
                        page_keys(
                            page,
                            &state.scorer.scoring(false),
                            &mut keys,
                        );
                        visit(state, list, position, page, &keys);
                    }
                }
            }
        };

        if self.workers <= 1 || self.states.len() <= 1 {
            work(0, &mut self.states);
        } else {
            let share = self.states.len().div_ceil(self.workers);
            thread::scope(|scope| {
                for (w, states) in
                    self.states.chunks_mut(share).enumerate()
                {
                    let work = &work;
                    scope.spawn(move || work(w * share, states));
                }
            });
        }
    }
}

/// Searches the `(nprobe, pool)` grid for the cheapest pair whose
/// recall@10 reaches `settings.target` on `queries`, whose exact
/// neighbours are `truth` ([`ExactPass`]), against the lists the
/// build wrote. `interrupt` runs between rounds, on the calling
/// thread.
pub(crate) fn calibrate(
    built: &Built,
    settings: &Settings,
    queries: &[Query],
    truth: Vec<Vec<Neighbour>>,
    interrupt: &dyn Fn(),
) -> Outcome {
    let entries: u64 =
        built.counts.iter().map(|&c| u64::from(c)).sum();
    let pools: Vec<u32> = match settings.pinned_pool {
        Some(pool) => vec![pool.min(MAX_TRACKED_POOL as u32)],
        None => POOL_GRID.to_vec(),
    };
    let mut sweep = Sweep::new(
        built,
        queries,
        truth,
        &pools,
        settings.workers,
        ROUND_BYTES,
        interrupt,
    );
    let levels = nprobe_levels(built.centroids.len());
    let rows_per_list = entries as f64 / built.centroids.len() as f64;

    cheapest(
        &levels,
        &pools,
        rows_per_list,
        settings.target,
        |nprobe, pools| {
            interrupt();
            sweep.stats(nprobe as usize, pools)
        },
    )
}

/// The cheapest pair of `levels` and `pools` ([`search`]), its probe
/// count then bisected toward the level below ([`refine`]).
/// `evaluate(nprobe, pools)` returns one [`Stats`] per pool.
pub(crate) fn cheapest(
    levels: &[u32],
    pools: &[u32],
    rows_per_list: f64,
    target: f64,
    mut evaluate: impl FnMut(u32, &[u32]) -> Vec<Stats>,
) -> Outcome {
    let mut chosen =
        search(levels, pools, rows_per_list, Aim::of(target), |i| {
            evaluate(levels[i], pools)
        });
    let mut refine_probes = 0;
    if let (Some(bar), Some(below)) =
        (chosen.held_to, chosen.level.checked_sub(1))
    {
        let pool = chosen.pool;
        let refined = refine(
            levels[below],
            chosen.nprobe,
            chosen.stats,
            bar,
            |nprobe| evaluate(nprobe, &[pool])[0],
        );
        chosen.nprobe = refined.nprobe;
        chosen.stats = refined.stats;
        refine_probes = refined.evaluations;
    }

    Outcome {
        nprobe: chosen.nprobe,
        pool: chosen.pool,
        recall: chosen.stats.mean(),
        samples: chosen.stats.queries,
        reached: chosen.reached,
        levels_scanned: chosen.levels_scanned,
        refine_probes,
    }
}

#[cfg(test)]
mod tests;
