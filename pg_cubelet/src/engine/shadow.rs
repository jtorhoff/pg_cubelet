//! The shadow test: how much more than after a rebuild a scan of
//! this index reads, without rebuilding it.
//!
//! A small sample of the rows is clustered as a build would cluster
//! the table: the shadow. The same queries then search both: how
//! many codes are read until [`TARGET`] of their true neighbours'
//! lists are reached, in the index's lists and in the shadow's. The
//! two share the queries and the neighbours, so most of the noise
//! cancels.
//!
//! The shadow's centroids are worse than a build's (few rows a list,
//! few iterations), by about as much every time: a fresh index reads
//! about [`FRESH`], not 0. The caller takes the reading after a
//! rebuild for its zero (`maintain::debt`).
//!
//! Measured on wiki_dpr (768d) and SIFT (128d), 50,000 to 670,000
//! rows, against the work a real rebuild saves at recall@10 0.95: on
//! indexes VACUUM had split the reading less its zero is within 0.05
//! (one standard deviation) with held-out queries, correlation 0.83.
//! Table rows for queries see less of a shift (about 0.5).
//!
//! The true neighbours come from the index's own codes, which are
//! poor for rows very far from every centroid: on a mixture moved by
//! 40 times its rows' spread the test read an excess of 0.17 for
//! 0.58, until VACUUM had split those lists and coded them anew. At
//! 3 times it read the same with every row rescored.
//!
//! The rows are sampled as they are walked, by algorithm R (Vitter,
//! "Random Sampling with a Reservoir", ACM TOMS 1985). Clean-room
//! from the paper: no code from any proprietary or third-party
//! implementation.

#![forbid(unsafe_code)]

use pgrx::prelude::*;

use super::{
    buffer::Index,
    cache::Directory,
    calibrate::{MIN_ROWS, MIN_SAMPLES, RESCORE_COST, TOP_K},
    chain::Walker,
    heap::{Heap, tid_of},
    groups::MIN_LISTS,
    kmeans::{KMeans, MAX_BATCH_ROWS, batch_lists, default_n_lists},
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::{Metric, normalise_into},
    options::{Options, build_parallelism},
    rng::{SplitMix64, domain},
    scan::{cached_directory, nearest},
};

/// The share of the true neighbours a search is to reach.
const TARGET: f64 = 0.95;
/// Sample rows a list of the shadow, and its Lloyd iterations. More
/// of either moved the zero, not the spread (64 rows and 10
/// iterations: 0.047 for 0.044), at up to 13 times the work.
const ROWS_PER_LIST: usize = 16;
const ITERATIONS: usize = 3;
/// Rows a list at least, up to [`ROOM_FACTOR`] times past
/// `cubelet.build_work_mem`.
const LEAST_ROWS_PER_LIST: usize = 4;
/// How far past `cubelet.build_work_mem` that least sample may go.
const ROOM_FACTOR: usize = 4;
/// Rows assigned to the shadow's lists between two checks for
/// interrupts.
const ASSIGNED_AT_ONCE: usize = 1_024;
/// Queries a test runs.
pub(crate) const QUERIES: usize = 300;
/// What a fresh index reads: the mean of nine builds, which read
/// -0.07 to -0.15. Later ones read -0.02 to -0.16.
pub(crate) const FRESH: f64 = -0.10;
/// Lists searched for a query's true neighbours, in times the
/// default probe count, and at least.
const TRUTH_PROBES: usize = 4;
const MIN_TRUTH_PROBES: usize = 64;
/// Candidates rescored for them, at least and at most: an index's
/// own pool goes to 100,000 (`rescore_multiplier`), and rescoring
/// twice that many a query could cost more than a rebuild.
const TRUTH_POOL: usize = 400;
const MOST_TRUTH_POOL: usize = 4_000;

/// A rebuild's CPU in scanned codes. Measured on an Apple M1: 9,100
/// to 10,400 a row at 768 dimensions, 4,100 to 4,800 at 128.
pub(crate) fn rebuild_codes(
    rows: f64,
    dim: u32,
) -> f64 {
    rows * (4_000.0 + 8.0 * f64::from(dim))
}

/// The CPU of clustering a sample of `rows` rows into `lists` lists,
/// in scanned codes, at most: every row against every centroid in
/// each iteration and in the assignment after them, though later
/// iterations compare fewer. A comparison is charged
/// 1 + dim / 512 codes, 2.5 at 768 dimensions, above the 1.5
/// measured (20 ns, where a code took 13).
fn clustering_codes(
    rows: usize,
    lists: usize,
    dim: u32,
) -> f64 {
    let compared = rows as f64 * lists as f64;

    compared
        * (ITERATIONS + 1) as f64
        * (1.0 + f64::from(dim) / 512.0)
}

/// What a test read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reading {
    /// Records in the lists, dead ones VACUUM has not swept among
    /// them.
    pub(crate) records: u64,
    pub(crate) queries: usize,
    /// Codes a search reads to reach [`TARGET`], here and in the
    /// shadow.
    pub(crate) codes: f64,
    pub(crate) shadow_codes: f64,
    /// What it reads here over the shadow's work, less 1, the
    /// rescore of the index's pool in both.
    pub(crate) overread: f64,
}

/// Why a test read nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Untestable {
    /// Every scan of an index with one untrained list reads every
    /// row.
    Flat,
    FewRecords(u64),
    /// Of the queries drawn, those that could be read.
    FewQueries(usize),
    /// A sample of [`LEAST_ROWS_PER_LIST`] rows a list is far past
    /// `cubelet.build_work_mem`.
    Memory {
        lists: usize,
    },
    /// Clustering a sample into this many lists costs more than a
    /// rebuild is taken to: `n_lists` is far past what the rows call
    /// for.
    Costly {
        lists: usize,
    },
    /// Fewer than two sampled rows a list.
    FewRows {
        rows: usize,
        lists: usize,
    },
    NoNeighbours,
}

impl std::fmt::Display for Untestable {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match self {
            Untestable::Flat => write!(
                f,
                "it is flat: every scan reads every row, as after a \
                 rebuild that stays flat"
            ),
            Untestable::FewRecords(n) => write!(
                f,
                "it holds {n} records, and a test needs {MIN_ROWS}"
            ),
            Untestable::FewQueries(n) => write!(
                f,
                "only {n} queries could be read, and a test needs \
                 {MIN_SAMPLES}"
            ),
            Untestable::FewRows { rows, lists } => write!(
                f,
                "a rebuild would make {lists} lists, too many for \
                 the {rows} rows a test samples: lower n_lists, or \
                 VACUUM the table if most of its rows are deleted, \
                 then REINDEX the index to have it tested again"
            ),
            Untestable::Memory { lists } => write!(
                f,
                "a sample for the {lists} lists of a rebuild takes \
                 over {ROOM_FACTOR} times cubelet.build_work_mem: \
                 raise it, or lower n_lists, then REINDEX the index \
                 to have it tested again"
            ),
            Untestable::Costly { lists } => write!(
                f,
                "a rebuild would make {lists} lists, and clustering \
                 a sample into so many costs more than a test may: \
                 lower n_lists, then REINDEX the index to have it \
                 tested again"
            ),
            Untestable::NoNeighbours => write!(
                f,
                "a search found none of its queries' neighbours"
            ),
        }
    }
}

impl Untestable {
    /// What to run for `index` (its quoted name) to be tested, where
    /// something can be done.
    pub(crate) fn remedy(
        &self,
        index: &str,
    ) -> Option<String> {
        let template = match self {
            Untestable::FewRows { .. }
            | Untestable::Costly { .. } => {
                "ALTER INDEX %s SET (n_lists = <fewer>); REINDEX \
                 INDEX CONCURRENTLY %s;"
            }
            Untestable::Memory { .. } => {
                "ALTER SYSTEM SET cubelet.build_work_mem = \
                 '<more>'; SELECT pg_reload_conf(); REINDEX \
                 INDEX CONCURRENTLY %s;"
            }
            Untestable::Flat
            | Untestable::FewRecords(_)
            | Untestable::FewQueries(_)
            | Untestable::NoNeighbours => return None,
        };
        let names: &[&dyn std::fmt::Display] =
            if matches!(self, Untestable::Memory { .. }) {
                &[&index]
            } else {
                &[&index, &index]
            };

        Some(crate::spi::format_sql(template, names))
    }
}

/// A record: its row, named as the list pages do.
type Tid = (u32, u16);

/// A query and the row it copies, left out of its own search.
struct Query {
    vector: Vec<f32>,
    row: Option<Tid>,
}

/// At least the records there are: every insert counts, deleted since
/// or not.
fn most_records(
    index: Index,
    meta: &MetaPage,
) -> usize {
    meta.total_vectors as usize
        + metapage::read_inserted_count_fresh(index) as usize
}

/// Why `index` cannot be tested as far as its metapage tells: asked
/// before its queries are read, which can cost far more than the
/// index holds.
pub(crate) fn refused(
    index: Index,
    meta: &MetaPage,
) -> Option<Untestable> {
    if meta.is_flat() {
        return Some(Untestable::Flat);
    }
    let most = most_records(index, meta);

    (most < MIN_ROWS).then_some(Untestable::FewRecords(most as u64))
}

/// Tests `index`, on `external` queries or else on rows of the
/// table.
pub(crate) fn measure(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    opts: &Options,
    external: Option<Vec<Vec<f32>>>,
) -> Result<Reading, Untestable> {
    if let Some(why) = refused(index, meta) {
        return Err(why);
    }
    let directory = cached_directory(index, meta);
    let mut rng = SplitMix64::for_domain(meta.seed, domain::SHADOW);
    // The rows drawn are few enough for the excess not to matter.
    let most = most_records(index, meta);
    let mut drawn = Reservoir::of(
        (ROWS_PER_LIST * lists_for(most, opts.n_lists))
            .min(MAX_BATCH_ROWS)
            + QUERIES,
    );
    let sizes = walk(index, meta, &directory, &mut |tid| {
        drawn.offer(tid, &mut rng)
    });
    let records: u64 = sizes.iter().sum();
    if records < MIN_ROWS as u64 {
        return Err(Untestable::FewRecords(records));
    }

    // Split before the sort by place: the reservoir is in no order.
    let mut rows = drawn.kept;
    rng.shuffle(&mut rows);
    let query_rows = if external.is_some() {
        Vec::new()
    } else {
        rows.split_off(rows.len() - QUERIES.min(rows.len() / 4))
    };
    let lists = lists_for(records as usize, opts.n_lists);
    let within = rows_within(lists, room(meta.dim as usize))
        .ok_or(Untestable::Memory { lists })?;
    rows.truncate(within);
    if rows.len() < 2 * lists {
        return Err(Untestable::FewRows {
            rows: rows.len(),
            lists,
        });
    }
    if clustering_codes(rows.len(), lists, meta.dim)
        > rebuild_codes(records as f64, meta.dim)
    {
        return Err(Untestable::Costly { lists });
    }
    let sample = read_rows(heap, meta, rows);
    let queries: Vec<Query> = match external {
        Some(vectors) => vectors
            .into_iter()
            .take(QUERIES)
            .map(|vector| Query { vector, row: None })
            .collect(),
        None => read_rows(heap, meta, query_rows)
            .into_iter()
            .map(|(row, vector)| Query {
                vector,
                row: Some(row),
            })
            .collect(),
    };
    if queries.len() < MIN_SAMPLES {
        return Err(Untestable::FewQueries(queries.len()));
    }
    if sample.len() < 2 * lists {
        return Err(Untestable::FewRows {
            rows: sample.len(),
            lists,
        });
    }

    let found = neighbours(index, heap, meta, &directory, &queries);
    let here: Vec<f64> = sizes.iter().map(|&n| n as f64).collect();
    let codes = codes_to_reach(
        ranked(&directory, meta.metric, &queries),
        &here,
        &found.lists,
    )
    .ok_or(Untestable::NoNeighbours)?;

    let shadow = Shadow::of(&sample, records, lists, meta, &mut rng);
    let shadow_codes = codes_to_reach(
        ranked(&shadow.directory, meta.metric, &queries),
        &shadow.sizes,
        &shadow.lists_of(&found.vectors, meta.metric),
    )
    .ok_or(Untestable::NoNeighbours)?;
    let rescore = RESCORE_COST * f64::from(meta.default_pool());

    Ok(Reading {
        records,
        queries: queries.len(),
        codes,
        shadow_codes,
        overread: (codes - shadow_codes) / (shadow_codes + rescore),
    })
}

/// The lists a rebuild of `rows` rows makes, within a build's own
/// bound: `n_lists` may ask for a million.
pub(super) fn lists_for(
    rows: usize,
    n_lists: u32,
) -> usize {
    let asked = match n_lists {
        0 => default_n_lists(rows),
        n => n,
    };

    batch_lists(rows, asked)
}

/// The sample's rows for `lists` lists where `room` vectors fit,
/// the shadow's centroids (twice), the queries and their neighbours
/// among them: [`ROWS_PER_LIST`] or as many as do, but at least
/// [`LEAST_ROWS_PER_LIST`], and never more than a build trains on
/// at once. `None` where the least takes over [`ROOM_FACTOR`] times
/// the room.
fn rows_within(
    lists: usize,
    room: usize,
) -> Option<usize> {
    let beside = 2 * lists + QUERIES * (1 + TOP_K);
    let least = (LEAST_ROWS_PER_LIST * lists).min(MAX_BATCH_ROWS);
    if least + beside > room.saturating_mul(ROOM_FACTOR) {
        return None;
    }

    let fit = room.saturating_sub(beside);
    let most = (ROWS_PER_LIST * lists).min(MAX_BATCH_ROWS);

    Some(fit.clamp(least, most))
}

/// The vectors `cubelet.build_work_mem` holds.
pub(crate) fn room(dim: usize) -> usize {
    let bytes = crate::gucs::BUILD_WORK_MEM.get() as usize * 1024;

    bytes / (dim * size_of::<f32>())
}

/// A uniform sample of a stream (algorithm R, module docs).
struct Reservoir {
    kept: Vec<Tid>,
    room: usize,
    seen: u32,
}

impl Reservoir {
    fn of(room: usize) -> Self {
        Reservoir {
            kept: Vec::new(),
            room,
            seen: 0,
        }
    }

    fn offer(
        &mut self,
        tid: Tid,
        rng: &mut SplitMix64,
    ) {
        self.seen += 1;
        if self.kept.len() < self.room {
            self.kept.push(tid);

            return;
        }
        let at = rng.next_bounded(self.seen) as usize;
        if at < self.room {
            self.kept[at] = tid;
        }
    }
}

/// Every list's records, each handed to `each`, and their count.
fn walk(
    index: Index,
    meta: &MetaPage,
    directory: &Directory,
    each: &mut impl FnMut(Tid),
) -> Vec<u64> {
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);

    (0..directory.n_entries())
        .map(|entry| {
            let mut n = 0;
            if directory.list_head(entry) != INVALID_BLOCK {
                walker.chain_pages(
                    directory.chain(entry),
                    &geometry,
                    |_, page| {
                        n += page.n as u64;
                        (0..page.n).for_each(|i| each(page.tid(i)));
                    },
                );
            }

            n
        })
        .collect()
}

/// The vectors of `rows` the snapshot sees, in the table's order, as
/// the index partitions them: unit for cosine.
fn read_rows(
    heap: Heap,
    meta: &MetaPage,
    mut rows: Vec<Tid>,
) -> Vec<(Tid, Vec<f32>)> {
    rows.sort_unstable();
    let mut fetch = heap.fetch();

    rows.into_iter()
        .filter_map(|row| {
            check_for_interrupts();

            fetch
                .visible(
                    tid_of(row),
                    meta.heap_attnum,
                    meta.dim as usize,
                )
                .map(|v| (row, in_partition_space(meta.metric, v)))
        })
        .collect()
}

fn in_partition_space(
    metric: Metric,
    vector: Vec<f32>,
) -> Vec<f32> {
    if metric != Metric::Cosine {
        return vector;
    }
    let mut unit = Vec::new();
    normalise_into(&vector, &mut unit);

    unit
}

/// The queries' true neighbours: the lists that hold them, and their
/// vectors, query by query.
struct Neighbours {
    lists: Vec<Vec<usize>>,
    vectors: Vec<Vec<Vec<f32>>>,
}

fn truth_pool(default_pool: usize) -> usize {
    (2 * default_pool).clamp(TRUTH_POOL, MOST_TRUTH_POOL)
}

/// The nearest [`TOP_K`] of each query, by a search several times as
/// wide and deep as the index's own.
fn neighbours(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    directory: &Directory,
    queries: &[Query],
) -> Neighbours {
    let probes = (TRUTH_PROBES * meta.default_nprobe() as usize)
        .max(MIN_TRUTH_PROBES);
    let pool = truth_pool(meta.default_pool() as usize);
    let mut found = Neighbours {
        lists: Vec::with_capacity(queries.len()),
        vectors: Vec::with_capacity(queries.len()),
    };
    let mut fetch = heap.fetch();
    for query in queries {
        check_for_interrupts();
        let near = nearest(
            index,
            heap,
            meta,
            directory,
            &query.vector,
            probes,
            pool,
        );
        let (lists, vectors) = near
            .into_iter()
            .filter(|&(tid, _)| Some(tid) != query.row)
            .take(TOP_K)
            .filter_map(|(tid, list)| {
                let vector = fetch.visible(
                    tid_of(tid),
                    meta.heap_attnum,
                    meta.dim as usize,
                )?;

                Some((list, in_partition_space(meta.metric, vector)))
            })
            .unzip();
        found.lists.push(lists);
        found.vectors.push(vectors);
    }

    found
}

/// Every query's lists of `directory`, in the order a scan probes
/// them: one query's at a time, as an index can have a million.
fn ranked(
    directory: &Directory,
    metric: Metric,
    queries: &[Query],
) -> impl Iterator<Item = Vec<usize>> {
    queries.iter().map(move |q| {
        check_for_interrupts();

        directory
            .ranked(metric, &q.vector)
            .into_iter()
            .map(|(list, _)| list)
            .collect()
    })
}

/// The sample clustered as a build would cluster the table.
struct Shadow {
    km: KMeans,
    /// The centroids again, to be ranked as an index's are.
    directory: Directory,
    /// The rows of the table each list stands for.
    sizes: Vec<f64>,
}

impl Shadow {
    fn of(
        sample: &[(Tid, Vec<f32>)],
        records: u64,
        lists: usize,
        meta: &MetaPage,
        rng: &mut SplitMix64,
    ) -> Self {
        let dim = meta.dim as usize;
        let mut rows: Vec<&[f32]> =
            sample.iter().map(|(_, v)| v.as_slice()).collect();
        // k-means starts from the first rows, and these are in the
        // table's order.
        rng.shuffle(&mut rows);
        let km = KMeans::train_batches(
            &mut rows,
            dim,
            lists as u32,
            meta.metric,
            SplitMix64::for_domain(meta.seed, domain::KMEANS),
            build_parallelism(),
            (0..ITERATIONS).inspect(|_| check_for_interrupts()),
            MIN_LISTS,
            |_| false,
        );
        let mut list_of = vec![0; rows.len()];
        let slots = list_of.chunks_mut(ASSIGNED_AT_ONCE);
        for (rows, lists) in rows.chunks(ASSIGNED_AT_ONCE).zip(slots)
        {
            check_for_interrupts();
            km.assign_rows(rows, meta.metric, lists);
        }
        let share = records as f64 / rows.len() as f64;
        let mut sizes = vec![0.0; km.centroids.len()];
        for &list in &list_of {
            sizes[list] += share;
        }
        let mut directory =
            Directory::try_with_capacity(dim, 0, sizes.len(), 0)
                .expect(
                    "pg_cubelet: the shadow's centroids are fewer \
                     than its sample",
                ); // internal
        for centroid in &km.centroids {
            directory.push(centroid.iter().copied(), 0, 0, |_, _| {});
        }

        Shadow {
            km,
            directory,
            sizes,
        }
    }

    /// The nearest list of each of `vectors`.
    fn lists_of(
        &self,
        vectors: &[Vec<Vec<f32>>],
        metric: Metric,
    ) -> Vec<Vec<usize>> {
        vectors
            .iter()
            .map(|near| {
                check_for_interrupts();
                let rows: Vec<&[f32]> =
                    near.iter().map(Vec::as_slice).collect();
                let mut lists = vec![0; rows.len()];
                self.km.assign_rows(&rows, metric, &mut lists);

                lists
            })
            .collect()
    }
}

/// The codes a search reads, on average, for the probe count at
/// which the queries have reached [`TARGET`] of their neighbours,
/// between two counts in proportion. `orders`: each query's lists,
/// nearest first; `sizes`: every list's rows; `holds`: the lists of
/// each query's neighbours. `None` without a neighbour.
fn codes_to_reach(
    orders: impl Iterator<Item = Vec<usize>>,
    sizes: &[f64],
    holds: &[Vec<usize>],
) -> Option<f64> {
    // `reached[p]`: neighbours in the `p + 1`-th list probed;
    // `read[p]`: the codes of those lists, of all queries.
    let (mut reached, mut read) =
        (vec![0u64; sizes.len()], vec![0.0; sizes.len()]);
    let mut total = 0u64;
    let mut place = vec![usize::MAX; sizes.len()];
    for (order, lists) in orders.zip(holds) {
        for (p, &list) in order.iter().enumerate() {
            place[list] = p;
            read[p] += sizes[list];
        }
        for &list in lists {
            total += 1;
            if let Some(n) = reached.get_mut(place[list]) {
                *n += 1;
            }
        }
        for list in order {
            place[list] = usize::MAX;
        }
    }
    if total == 0 {
        return None;
    }
    let goal = TARGET * total as f64;
    let (mut have, mut codes) = (0.0, 0.0);
    for (n, more) in reached.iter().zip(&read) {
        let n = *n as f64;
        if have + n >= goal {
            codes += more * (goal - have) / n.max(1.0);
            break;
        }
        have += n;
        codes += more;
    }

    Some(codes / holds.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reach(
        orders: &[Vec<usize>],
        sizes: &[f64],
        holds: &[Vec<usize>],
    ) -> Option<f64> {
        codes_to_reach(orders.iter().cloned(), sizes, holds)
    }

    /// Two queries, ten neighbours each, in lists of 100, 10 and 1
    /// rows: every one in the first list probed, or one in twenty in
    /// the second and third.
    #[test]
    fn codes_are_counted_to_the_target_in_proportion() {
        let sizes = [100.0, 10.0, 1.0];
        let orders = vec![vec![0, 1, 2], vec![1, 0, 2]];
        let first = vec![vec![0; 10], vec![1; 10]];
        // 95% of 20 is 19 of the 20 the first probe finds.
        assert_eq!(
            reach(&orders, &sizes, &first),
            Some(110.0 * 0.95 / 2.0)
        );

        let mut second = first.clone();
        second[0][0] = 1;
        // 19 by the first probe.
        assert_eq!(
            reach(&orders, &sizes, &second),
            Some(110.0 / 2.0)
        );
        second[1][0] = 0;
        // 18, then one of the second probe's two.
        assert_eq!(
            reach(&orders, &sizes, &second),
            Some((110.0 + 110.0 / 2.0) / 2.0)
        );
    }

    /// A list no query ranks holds neighbours no probe reaches: every
    /// list is read.
    #[test]
    fn a_neighbour_out_of_reach_reads_every_list() {
        let orders = vec![vec![0, 1]];
        let codes = reach(&orders, &[5.0, 7.0, 9.0], &[vec![2; 10]]);
        assert_eq!(codes, Some(12.0));
        assert_eq!(reach(&orders, &[5.0, 7.0], &[vec![]]), None);
        assert_eq!(reach(&[], &[], &[]), None);
    }

    /// Less memory thins the sample, down to 4 rows a list.
    #[test]
    fn the_sample_shrinks_to_the_memory() {
        let beside: usize = 2 * 100 + 11 * 300;
        for (room, rows) in [
            (beside + 9_999, Some(1_600)),
            (beside + 1_599, Some(1_599)),
            (beside + 399, Some(400)),
            // 400 rows and what is beside them, in four rooms.
            ((beside + 400).div_ceil(4), Some(400)),
            ((beside + 400).div_ceil(4) - 1, None),
        ] {
            assert_eq!(rows_within(100, room), rows, "{room}");
        }
    }

    /// `n_lists` of a million asks no more of a test than of a
    /// build.
    #[test]
    fn a_test_is_bounded_as_a_build_is() {
        assert_eq!(lists_for(1_000_000, 0), 1_000);
        assert_eq!(lists_for(1_000_000, 50), 50);
        assert_eq!(lists_for(5_000_000, 1_000_000), MAX_BATCH_ROWS);
        assert_eq!(lists_for(600, 1_000), 600);
        assert_eq!(
            rows_within(MAX_BATCH_ROWS, usize::MAX),
            Some(MAX_BATCH_ROWS)
        );
    }

    /// The lists a build makes by itself cost a small part of it at
    /// any size, and so do many more; a hundred times as many do not.
    #[test]
    fn a_test_clusters_for_less_than_a_rebuild() {
        let share = |rows: usize, n_lists: u32| {
            let lists = lists_for(rows, n_lists);
            let sampled = rows_within(lists, usize::MAX).unwrap();

            clustering_codes(sampled.min(rows), lists, 768)
                / rebuild_codes(rows as f64, 768)
        };
        for rows in [500, 75_000, 1_000_000, 100_000_000] {
            assert!(
                share(rows, 0) < 0.1,
                "{rows}: {}",
                share(rows, 0)
            );
        }
        assert!(share(75_000, 1_500) < 1.0);
        assert!(share(100_000, 49_000) > 10.0);
    }

    #[test]
    fn a_pinned_pool_does_not_widen_the_truth_without_end() {
        for (default, pool) in
            [(100, 400), (1_000, 2_000), (100_000, 4_000)]
        {
            assert_eq!(truth_pool(default), pool);
        }
    }

    /// As a build partitions them: cosine's rows by direction alone.
    #[test]
    fn a_cosine_test_reads_unit_vectors() {
        let row = || vec![30.0, 0.0, -40.0];
        let unit = in_partition_space(Metric::Cosine, row());
        for (got, want) in unit.iter().zip([0.6f32, 0.0, -0.8]) {
            assert!((got - want).abs() < 1e-6, "{unit:?}");
        }
        for metric in [Metric::L2, Metric::Ip] {
            assert_eq!(in_partition_space(metric, row()), row());
        }
    }

    #[test]
    fn a_reservoir_keeps_every_row_as_often() {
        let mut kept = [0u32; 50];
        let mut rng = SplitMix64::new(7);
        for _ in 0..4_000 {
            let mut drawn = Reservoir::of(10);
            for i in 0..50 {
                drawn.offer((i, 1), &mut rng);
            }
            assert_eq!(drawn.kept.len(), 10);
            for (i, _) in drawn.kept {
                kept[i as usize] += 1;
            }
        }
        // 800 expected each, a standard deviation of 25.
        assert!(
            kept.iter().all(|n| (680..920).contains(n)),
            "{kept:?}"
        );
    }
}
