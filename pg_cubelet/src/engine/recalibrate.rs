//! Calibration without a rebuild: the probe count a scan of the
//! index as it is now needs for its `target_recall`.
//!
//! The build's count (`engine::calibrate`) is grown with the lists
//! VACUUM splits, which holds for rows like the built ones. Measured
//! on wiki_dpr and SIFT, 100,000 rows aged by as many of topics the
//! build never saw: recall@10 0.94 on average for 0.97 when built,
//! and 0.92 once the built rows were gone.
//!
//! No pass over the table: a query's true neighbours come from a
//! search several times as deep as the index's own, as the shadow
//! test's do, and the index's own search then runs at one probe
//! count after another. Nothing but the metapage is written. The
//! pool stays: only a build measures one.

#![forbid(unsafe_code)]

use super::{
    blockscan::nan_last,
    buffer::Index,
    cache::Ranking,
    calibrate::{
        MIN_ROWS, MIN_SAMPLES, Outcome, REFINE_EVALUATIONS,
        RESCORE_COST, Stats, TOP_K, cheapest, nprobe_levels,
    },
    heap::Heap,
    metapage::MetaPage,
    rng::{SplitMix64, domain},
    scan::{cached_directory, nearest},
    shadow::{
        MOST_TRUTH_POOL, QUERIES, Query, Reservoir, Tid,
        most_records, read_rows, rebuild_codes, truth_pool, walk,
    },
};

/// Lists searched for a query's true neighbours, in times the
/// default probe count, and at least.
const TRUTH_PROBES: usize = 8;
const MIN_TRUTH_PROBES: usize = 256;
/// Codes the worker spends on any index, a second or a few, even
/// where a rebuild takes fewer.
const ALWAYS: f64 = 5e8;
/// The share of the sampled records without a visible row, an insert
/// not committed or a row deleted, that makes a second look
/// worthwhile once the transactions of now have ended.
const UNSEEN: f64 = 0.1;

/// What a calibration measured.
pub(crate) struct Measured {
    pub(crate) found: Outcome,
    /// The lists it was measured with.
    pub(crate) lists: u32,
    /// Records in them, dead ones VACUUM has not swept among them.
    pub(crate) records: u64,
    /// Whether many of those had no visible row ([`UNSEEN`]).
    pub(crate) unseen: bool,
}

/// Why an index's probe count cannot be measured, or is not to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unmeasurable {
    /// Every scan of an index with one untrained list reads every
    /// row.
    Flat,
    /// Built flat and split since: the count it scans with grows
    /// with its lists, and a measured one would not, for want of
    /// lists the build trained.
    BuiltFlat,
    /// Live rows, about.
    FewRows(u64),
    /// Of the queries drawn, those that could be read.
    FewQueries(usize),
    /// Too few queries found ten neighbours.
    NoNeighbours,
    /// More work than a rebuild, for the worker.
    Costly { lists: u32 },
}

impl std::fmt::Display for Unmeasurable {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match self {
            Unmeasurable::Flat => {
                write!(f, "it is flat: every scan reads every row")
            }
            Unmeasurable::BuiltFlat => write!(
                f,
                "it was built on too few rows for lists, and only a \
                 rebuild calibrates it"
            ),
            Unmeasurable::FewRows(n) => write!(
                f,
                "it has about {n} live rows, and calibrating needs \
                 {MIN_ROWS}"
            ),
            Unmeasurable::FewQueries(n) => write!(
                f,
                "only {n} queries could be read, and calibrating \
                 needs {MIN_SAMPLES}"
            ),
            Unmeasurable::NoNeighbours => write!(
                f,
                "fewer than {MIN_SAMPLES} queries found {TOP_K} live \
                 rows near them: VACUUM the table"
            ),
            Unmeasurable::Costly { lists } => write!(
                f,
                "searching its {lists} lists as often as calibrating \
                 takes costs more than a rebuild"
            ),
        }
    }
}

/// The lists a truth search reads and the probe counts tried, of an
/// index of `lists` lists that scans probe `default` of. A search
/// more than half as deep as the truth's would count what both miss
/// as found.
fn depths(
    lists: usize,
    default: usize,
) -> (usize, Vec<u32>) {
    let deep =
        (TRUTH_PROBES * default).max(MIN_TRUTH_PROBES).min(lists);
    let most = if deep == lists {
        lists
    } else {
        deep / 2
    };
    let levels = nprobe_levels(lists)
        .into_iter()
        .filter(|&n| n as usize <= most)
        .collect();

    (deep, levels)
}

/// What a list costs a search besides its codes, in codes: about 1
/// us at 768 dimensions, 0.5 to 0.7 of it the query made ready for
/// it (M1, `bench/vector/kernels`' `and_popcount`), the rest its
/// page.
fn probe_codes(dim: u32) -> f64 {
    25.0 + f64::from(dim) / 15.0
}

/// The codes a calibration reads at most, as `engine::calibrate`
/// counts them: as if each search ranked every centroid.
fn most_codes(
    rows: f64,
    lists: usize,
    dim: u32,
    default: usize,
    pool: usize,
) -> f64 {
    let (deep, levels) = depths(lists, default);
    let rank = lists as f64 * (1.0 + f64::from(dim) / 512.0);
    let search = |probes: usize, pool: usize| {
        rank + probes as f64
            * (probe_codes(dim) + rows / lists as f64)
            + RESCORE_COST * pool as f64
    };
    let last = levels.last().map_or(1, |&n| n as usize);
    let tried: f64 =
        levels.iter().map(|&n| search(n as usize, pool)).sum();

    QUERIES as f64
        * (search(deep, truth_pool(pool))
            + tried
            + REFINE_EVALUATIONS as f64 * search(last, pool))
}

/// The rows a scan rescores here. More than this, pinned by
/// `rescore_multiplier`, misses no more.
fn pool_of(meta: &MetaPage) -> usize {
    (meta.default_pool() as usize).min(MOST_TRUTH_POOL)
}

/// Why `index` is not measured as far as its metapage tells: asked
/// before its queries are read, which can cost far more than the
/// index holds. The worker serves every owner, so with the `rows` it
/// counts it takes no index that costs it more than a rebuild.
pub(crate) fn refused(
    index: Index,
    meta: &MetaPage,
    rows: Option<f64>,
) -> Option<Unmeasurable> {
    if meta.is_flat() {
        return Some(Unmeasurable::Flat);
    }
    if meta.built_flat() {
        return Some(Unmeasurable::BuiltFlat);
    }
    let most = most_records(index, meta);
    if most < MIN_ROWS {
        return Some(Unmeasurable::FewRows(most as u64));
    }
    // Not `most`, which deletes leave as it is.
    let rows = rows?;
    let codes = most_codes(
        rows,
        meta.n_lists as usize,
        meta.dim,
        meta.default_nprobe() as usize,
        pool_of(meta),
    );
    let limit = rebuild_codes(rows, meta.dim).max(ALWAYS);

    (codes > limit).then_some(Unmeasurable::Costly {
        lists: meta.n_lists,
    })
}

/// The keys of the nearest [`TOP_K`] of `found`, a search's rows best
/// first, without the query's `own` row.
fn top_keys(
    found: Vec<(f32, Tid, usize)>,
    own: Option<Tid>,
) -> Vec<f32> {
    found
        .into_iter()
        .filter(|&(_, tid, _)| Some(tid) != own)
        .take(TOP_K)
        .map(|(key, ..)| key)
        .collect()
}

/// The cheapest probe count, at the index's pool, whose recall@10
/// reaches `target` on `external` queries, or else on rows of the
/// table, each left out of its own search. Of an index that is not
/// [`refused`].
pub(crate) fn measure(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    target: f64,
    external: Option<Vec<Vec<f32>>>,
) -> Result<Measured, Unmeasurable> {
    // Of `meta`'s generation or a later one, with more lists.
    let directory = cached_directory(index, meta);
    let mut rng =
        SplitMix64::for_domain(meta.seed, domain::CALIBRATION);
    let mut drawn = Reservoir::of(QUERIES);
    let sizes = walk(index, meta, &directory, &mut |tid| {
        drawn.offer(tid, &mut rng)
    });
    let records: u64 = sizes.iter().sum();
    let sampled = drawn.kept.len().max(1) as f64;
    let rows = read_rows(heap, meta, drawn.kept);
    let live = (records as f64 * rows.len() as f64 / sampled) as u64;
    if live < MIN_ROWS as u64 {
        return Err(Unmeasurable::FewRows(live));
    }
    let unseen = sampled - rows.len() as f64 >= UNSEEN * sampled;
    let queries: Vec<Query> = match external {
        Some(vectors) => vectors
            .into_iter()
            .map(|vector| Query { vector, row: None })
            .collect(),
        None => rows
            .into_iter()
            .map(|(row, vector)| Query {
                vector,
                row: Some(row),
            })
            .collect(),
    };
    if queries.len() < MIN_SAMPLES {
        return Err(Unmeasurable::FewQueries(queries.len()));
    }

    let top = |ranking, query: &Query, probes, pool| {
        let lists = directory.ranked_first(
            ranking,
            meta.metric,
            &query.vector,
            probes,
        );
        let found = nearest(
            index,
            heap,
            meta,
            &directory,
            &query.vector,
            &lists,
            pool,
        );

        top_keys(found, query.row)
    };
    let lists = directory.n_entries();
    let (deep, levels) =
        depths(lists, meta.default_nprobe() as usize);
    let pool = pool_of(meta);
    // With the farthest true neighbour's key. One among deleted rows
    // finds too few at any probe count.
    let queries: Vec<(Query, f32)> = queries
        .into_iter()
        .filter_map(|query| {
            let near =
                top(Ranking::Every, &query, deep, truth_pool(pool));
            let reach = *near.get(TOP_K - 1)?;

            Some((query, reach))
        })
        .collect();
    if queries.len() < MIN_SAMPLES {
        return Err(Unmeasurable::NoNeighbours);
    }

    // With one pool, a pair costs by its probe count alone.
    let found = cheapest(
        &levels,
        &[pool as u32],
        1.0,
        target,
        |nprobe, _| {
            let hits: Vec<u8> = queries
                .iter()
                .map(|(query, reach)| {
                    // In a scan's order.
                    top(
                        Ranking::ByGroups,
                        query,
                        nprobe as usize,
                        pool,
                    )
                    .into_iter()
                    .filter(|&key| nan_last(key, *reach).is_le())
                    .count() as u8
                })
                .collect();

            vec![Stats::of_hits(&hits)]
        },
    );

    Ok(Measured {
        found,
        lists: lists as u32,
        records,
        unseen,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row is no neighbour of its own, and eleven others are one
    /// too many.
    #[test]
    fn a_query_row_is_not_its_own_neighbour() {
        let found: Vec<(f32, Tid, usize)> =
            (0..12).map(|i| (i as f32, (i, 1), 0)).collect();
        let keys = top_keys(found.clone(), Some((0, 1)));
        assert_eq!(
            keys,
            (1..=10).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(top_keys(found, None).last(), Some(&9.0));
    }

    /// Half the truth's depth at most, or every list where the truth
    /// reads them all.
    #[test]
    fn no_probe_count_is_tried_past_half_the_truths_depth() {
        let (deep, levels) = depths(100, 13);
        assert_eq!((deep, levels.last()), (100, Some(&100)));
        let (deep, levels) = depths(1_000, 26);
        assert_eq!((deep, levels.last()), (256, Some(&100)));
        let (deep, levels) = depths(10_000, 50);
        assert_eq!((deep, levels.last()), (400, Some(&200)));
    }

    /// The worker calibrates what builds make by themselves, at any
    /// size, and no index with a list for nearly every row.
    #[test]
    fn a_calibration_costs_less_than_a_rebuild() {
        let share = |rows: f64, lists: usize, default, pool| {
            most_codes(rows, lists, 768, default, pool)
                / rebuild_codes(rows, 768).max(ALWAYS)
        };
        for (rows, lists, default) in [
            (500.0, 23, 13),
            (100_000.0, 317, 13),
            (1e6, 1_000, 26),
            (1e8, 10_000, 50),
        ] {
            let usual = share(rows, lists, default, 100);
            assert!(usual < 0.5, "{rows}: {usual}");
        }
        assert!(share(1e5, 100_000, 1_265, 1_000) > 1.0);
        // Few rows a list: the probes themselves.
        assert!(share(4e5, 100_000, 100_000, 100) > 1.0);
        // The lists stay when their rows are deleted.
        assert!(share(1e3, 100_000, 1_265, 100) > 1.0);
        assert!(share(1e5, 317, 13, MOST_TRUTH_POOL) > 1.0);
    }
}
