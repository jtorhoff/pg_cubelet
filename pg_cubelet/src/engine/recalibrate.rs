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
    calibrate::{
        MIN_SAMPLES, Outcome, Stats, TOP_K, cheapest, nprobe_levels,
    },
    heap::Heap,
    metapage::MetaPage,
    rng::{SplitMix64, domain},
    scan::{cached_directory, nearest},
    shadow::{
        self, MOST_TRUTH_POOL, QUERIES, Query, Reservoir, Untestable,
        read_rows, truth_pool, walk,
    },
};

/// Lists searched for a query's true neighbours, in times the
/// default probe count, and at least.
const TRUTH_PROBES: usize = 8;
const MIN_TRUTH_PROBES: usize = 256;

/// The cheapest probe count, at the index's pool, whose recall@10
/// reaches `target` on `external` queries, or else on rows of the
/// table, each left out of its own search.
pub(crate) fn measure(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    target: f64,
    external: Option<Vec<Vec<f32>>>,
) -> Result<Outcome, Untestable> {
    if let Some(why) = shadow::refused(index, meta) {
        return Err(why);
    }
    let directory = cached_directory(index, meta);
    let queries = match external {
        Some(vectors) => vectors
            .into_iter()
            .map(|vector| Query { vector, row: None })
            .collect(),
        None => {
            let mut rng = SplitMix64::for_domain(
                meta.seed,
                domain::CALIBRATION,
            );
            let mut drawn = Reservoir::of(QUERIES);
            walk(index, meta, &directory, &mut |tid| {
                drawn.offer(tid, &mut rng)
            });

            read_rows(heap, meta, drawn.kept)
                .into_iter()
                .map(|(row, vector)| Query {
                    vector,
                    row: Some(row),
                })
                .collect::<Vec<_>>()
        }
    };
    if queries.len() < MIN_SAMPLES {
        return Err(Untestable::FewQueries(queries.len()));
    }

    let top = |query: &Query, probes: usize, pool: usize| {
        nearest(
            index,
            heap,
            meta,
            &directory,
            &query.vector,
            probes,
            pool,
        )
        .into_iter()
        .filter(|&(_, tid, _)| Some(tid) != query.row)
        .take(TOP_K)
        .map(|(key, ..)| key)
        .collect::<Vec<f32>>()
    };
    let lists = directory.n_entries();
    let deep = (TRUTH_PROBES * meta.default_nprobe() as usize)
        .max(MIN_TRUTH_PROBES)
        .min(lists);
    // One pinned higher (`rescore_multiplier`) misses no more than
    // this one does, and is not what is stored.
    let pool = meta.default_pool().min(MOST_TRUTH_POOL as u32);
    // The farthest true neighbour's key, a query each.
    let reach: Vec<f32> = queries
        .iter()
        .map(|q| top(q, deep, truth_pool(pool as usize)))
        .map(|near| near.last().copied().unwrap_or(f32::NAN))
        .collect();
    // A search half as deep as the truth's would count what both
    // miss as found.
    let most = if deep == lists {
        lists
    } else {
        deep / 2
    };
    let levels: Vec<u32> = nprobe_levels(lists)
        .into_iter()
        .filter(|&n| n as usize <= most)
        .collect();

    // With one pool, a pair costs by its probe count alone.
    Ok(cheapest(&levels, &[pool], 1.0, target, |nprobe, _| {
        let hits: Vec<u8> = queries
            .iter()
            .zip(&reach)
            .map(|(query, &reach)| {
                top(query, nprobe as usize, pool as usize)
                    .into_iter()
                    .filter(|&key| nan_last(key, reach).is_le())
                    .count() as u8
            })
            .collect();

        vec![Stats::of_hits(&hits)]
    }))
}
