use super::*;
use std::borrow::Cow;

use crate::engine::{
    cache::{Directory, Shape},
    kmeans::KMeans,
    metapage::INVALID_BLOCK,
    metric::{exact_distance, in_index_space},
    options::fallback_nprobe,
    pages::{ListBody, ListRecord, list_entries_per_page},
    rabitq::{self, Code, EncodeScratch},
    testkit::{self as tk, MixtureSpec},
};

thread_local! {
    /// Pairs the exact pass ranked on this thread.
    pub(super) static RANKED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

fn stats_at(permille: u32) -> Stats {
    let total = 10 * permille;
    let (base, extra) =
        ((total / 1000) as u8, (total % 1000) as usize);
    let mut hits = vec![base + 1; extra];
    hits.resize(1000, base);

    Stats::of_hits(&hits)
}

#[test]
fn stats_are_exact_integer_sums_and_the_bound_is_the_mean_less_two_standard_errors()
 {
    let s = Stats::of_hits(&[10, 10, 9, 10]);
    assert_eq!((s.sum, s.sum_sq, s.queries), (39, 381, 4));
    assert!((s.mean() - 0.975).abs() < 1e-12);
    assert!((s.std_err() - 0.025).abs() < 1e-12);
    assert!((s.lower_bound() - 0.925).abs() < 1e-12);
    let flat = Stats::of_hits(&[9; 50]);
    assert_eq!(
        (flat.mean(), flat.std_err(), flat.lower_bound()),
        (0.9, 0.0, 0.9)
    );
    assert_eq!(Stats::default().mean(), 0.0);
    assert!(
        Stats::of_hits(&[10]).lower_bound() < 0.0,
        "one query proves nothing"
    );
}

#[test]
fn the_sample_is_two_percent_of_the_rows_between_50_and_200_within_the_exact_pass_budget()
 {
    let table = [
        (500, 50),
        (2_500, 50),
        (5_000, 100),
        (9_999, 199),
        (10_000, 200),
        (20_000, 200),
        (300_000, 200),
        (1_000_000, 200),
        (1_500_000, 133),
        (2_000_000, 100),
        (4_000_000, 50),
        (10_000_000, 50),
        (100_000_000, 50),
    ];
    for (rows, want) in table {
        assert_eq!(sample_size(rows), want, "rows = {rows}");
    }
    let mut previous = usize::MAX;

    for rows in (MIN_ROWS..=20_000_000).step_by(7_919) {
        let s = sample_size(rows);
        assert!(
            (MIN_SAMPLES..=MAX_SAMPLES).contains(&s),
            "rows = {rows}: {s}"
        );
        if s > MIN_SAMPLES {
            assert!(
                s <= rows / SAMPLE_ROW_DIVISOR,
                "rows = {rows}: {s}"
            );
            assert!(
                s as u64 * rows as u64 <= TRUTH_BUDGET,
                "rows = {rows}: {s}"
            );
        }
        if rows >= 10_000 {
            assert!(
                s <= previous,
                "rows = {rows}: {s} after {previous}"
            );
            previous = s;
        }
    }
}

#[test]
fn sample_rows_are_distinct_ascending_in_range_and_a_function_of_the_seed()
 {
    for (rows, count) in
        [(500, 50), (1_000, 200), (60, 60), (10_000, 1)]
    {
        let sample = sample_rows(rows, count, 7);
        assert_eq!(sample.len(), count);
        assert!(
            sample.windows(2).all(|w| w[0] < w[1]),
            "ascending and distinct"
        );
        assert!(sample.iter().all(|&r| (r as usize) < rows));
        assert_eq!(sample, sample_rows(rows, count, 7));
    }
    assert_ne!(sample_rows(1_000, 50, 1), sample_rows(1_000, 50, 2));
    assert_eq!(sample_rows(60, 60, 3), (0..60).collect::<Vec<u32>>());
}

/// The rows an index's calibration samples are a function of its
/// seed: pinned, so moving the draw cannot change them unnoticed.
#[test]
fn sample_rows_are_pinned_for_a_seed() {
    assert_eq!(sample_rows(1_000, 5, 7), [99, 338, 499, 593, 638]);
    assert_eq!(
        sample_rows(100_000, 8, 3),
        [6512, 21909, 64820, 74111, 79926, 83649, 83971, 85052]
    );
}

#[test]
fn probe_counts_are_the_grid_then_steps_of_one_and_a_half_and_one_and_a_third_up_to_the_lists()
 {
    let to = |n: usize| nprobe_levels(n);
    assert_eq!(
        to(1000),
        [
            8, 12, 16, 25, 37, 50, 75, 100, 150, 200, 300, 400, 600,
            800, 1000
        ]
    );
    assert_eq!(to(142), [8, 12, 16, 25, 37, 50, 75, 100, 142]);
    assert_eq!(to(25), [8, 12, 16, 25]);
    assert_eq!(to(20), [8, 12, 16, 20]);
    assert_eq!(to(200), [8, 12, 16, 25, 37, 50, 75, 100, 150, 200]);
    assert_eq!(
        to(201),
        [8, 12, 16, 25, 37, 50, 75, 100, 150, 200, 201]
    );
    assert_eq!((to(8), to(5), to(1)), (vec![8], vec![5], vec![1]));
    let big = to(1_000_000);
    assert_eq!(big.last(), Some(&1_000_000));
    assert!(
        big.windows(2).all(|w| w[0] < w[1]) && big.len() <= 40,
        "{big:?}"
    );
}

#[test]
fn a_pair_costs_its_scanned_codes_plus_100_per_rescored_row() {
    assert_eq!(pair_cost(16, 200, 1000.0), 36_000.0);
    assert_eq!(pair_cost(25, 100, 1000.0), 35_000.0);
    assert_eq!(pair_cost(12, 300, 1000.0), 42_000.0);
    assert!(pair_cost(8, 100, 50.0) < pair_cost(8, 200, 50.0));
}

/// A bar without the offset: the goal is the target.
fn plain(target: f64) -> Aim {
    Aim {
        goal: target,
        floor: target,
    }
}

fn run_search_for(
    aim: Aim,
    levels: &[u32],
    pools: &[u32],
    rows_per_list: f64,
    recall: impl Fn(u32, u32) -> u32,
) -> (Chosen, Vec<u32>) {
    let mut scanned = Vec::new();
    let chosen = search(levels, pools, rows_per_list, aim, |i| {
        scanned.push(levels[i]);
        pools
            .iter()
            .map(|&p| stats_at(recall(levels[i], p)))
            .collect()
    });

    (chosen, scanned)
}

fn run_search(
    levels: &[u32],
    pools: &[u32],
    rows_per_list: f64,
    recall: impl Fn(u32, u32) -> u32,
) -> (Chosen, Vec<u32>) {
    run_search_for(plain(0.95), levels, pools, rows_per_list, recall)
}

#[test]
fn the_search_keeps_the_cheapest_pair_and_stops_at_a_level_that_cannot_beat_it()
 {
    let recall = |nprobe: u32, pool: u32| match (nprobe, pool) {
        (8, _) => 600,
        (12, _) => 700,
        (16, 100) => 900,
        (16, 200) => 920,
        (16, 300) => 940,
        (16, _) => 970,
        (25, 100) => 930,
        (25, _) => 970,
        _ => 990,
    };
    let pools = [100, 200, 300, 500, 1000, 2000];
    let (chosen, scanned) =
        run_search(&[8, 12, 16, 25, 37, 50], &pools, 1000.0, recall);
    assert_eq!(
        (chosen.nprobe, chosen.pool, chosen.reached),
        (25, 200, true)
    );
    assert_eq!(
        scanned,
        [8, 12, 16, 25],
        "37 lists cost at least 47,000 against 45,000"
    );
    assert_eq!(chosen.levels_scanned, 4);
}

#[test]
fn a_target_no_pair_reaches_keeps_the_cheapest_pair_near_the_best_recall()
 {
    let recall = |nprobe: u32, pool: u32| match (nprobe, pool) {
        (25, 1000) => 897,
        (25, 2000) => 899,
        (37, 1000) => 898,
        (37, 2000) | (50, 2000) => 900,
        _ => 800,
    };
    let pools = [100, 200, 300, 500, 1000, 2000];
    let (chosen, scanned) =
        run_search(&[8, 12, 16, 25, 37, 50], &pools, 1000.0, recall);
    assert_eq!(
        (chosen.nprobe, chosen.pool, chosen.reached),
        (25, 1000, false)
    );
    assert_eq!(
        scanned.len(),
        6,
        "nothing reached the target: every level is scanned"
    );
    assert!((chosen.stats.mean() - 0.897).abs() < 1e-9);
}

#[test]
fn the_target_is_held_against_the_mean_less_two_standard_errors() {
    let noisy = |hits_high: usize, low: u8| {
        let mut hits = vec![10u8; hits_high];
        hits.resize(100, low);
        Stats::of_hits(&hits)
    };
    let (wide, narrow) = (noisy(88, 6), noisy(97, 7));
    assert!(
        wide.mean() >= 0.95 && wide.lower_bound() < 0.95,
        "{wide:?}"
    );
    assert!(narrow.lower_bound() >= 0.95, "{narrow:?}");
    let chosen =
        search(&[16, 25], &[100], 1000.0, plain(0.95), |i| {
            vec![if i == 0 {
                wide
            } else {
                narrow
            }]
        });
    assert_eq!((chosen.nprobe, chosen.reached), (25, true));
}

#[test]
fn a_pinned_pool_searches_the_probe_count_alone() {
    let recall = |nprobe: u32, _pool: u32| {
        if nprobe >= 25 {
            970
        } else {
            940
        }
    };
    let (chosen, scanned) =
        run_search(&[8, 12, 16, 25, 37], &[300], 1000.0, recall);
    assert_eq!(
        (chosen.nprobe, chosen.pool, chosen.reached),
        (25, 300, true)
    );
    assert_eq!(scanned, [8, 12, 16, 25]);
}

#[test]
fn equal_costs_keep_the_smaller_probe_count() {
    let recall = |nprobe: u32, pool: u32| {
        if nprobe == 50 && pool == 100 {
            800
        } else {
            970
        }
    };
    let (chosen, scanned) =
        run_search(&[50, 150], &[100, 200], 100.0, recall);
    assert_eq!((chosen.nprobe, chosen.pool), (50, 200));
    assert_eq!(scanned, [50], "(150, 100) costs the same 25,000");
}

struct Fixture {
    vectors: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
    centroids: Vec<Vec<f32>>,
    /// The centroids rotated, as a scan has them.
    rotated: Vec<Vec<f32>>,
    grouping: Grouping,
    lists: Vec<Vec<u32>>,
    codes: Vec<u8>,
    rnorm: Vec<f32>,
    dot: Vec<f32>,
    rc: Vec<f32>,
    metric: Metric,
    seed: u64,
}

fn spec(
    dim: usize,
    components: usize,
) -> MixtureSpec {
    MixtureSpec {
        dim,
        components,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 8,
        factor_std: (0.5f64 / 8.0).sqrt(),
        noise_norm: 0.6,
        scale_range: None,
    }
}

/// The rotated centroids a scan's directory holds.
fn rotated_for_a_scan(
    centroids: &[Vec<f32>],
    rotation: &Rotation,
) -> Vec<Vec<f32>> {
    let shape = Shape {
        dim: centroids[0].len(),
        padded: rotation.padded(),
        lists: centroids.len(),
        groups: 1,
    };
    let mut directory = Directory::private(shape, 0).unwrap();
    for centroid in centroids {
        directory.push(centroid.iter().copied(), 1, 1, |c, out| {
            out.copy_from_slice(&rotation.apply(c))
        });
    }

    (0..centroids.len()).map(|i| directory.rotated(i)).collect()
}

fn fixture_of(
    vectors: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
    n_lists: u32,
    metric: Metric,
) -> Fixture {
    let seed = 0xFA57;
    let dim = vectors[0].len();
    let refs: Vec<&[f32]> =
        vectors.iter().map(Vec::as_slice).collect();
    let km = KMeans::train(&refs, dim, n_lists, metric, seed, 0);
    let rotation = Rotation::new(seed, dim);
    let mut f = Fixture {
        vectors: Vec::new(),
        queries,
        centroids: km.centroids.clone(),
        rotated: rotated_for_a_scan(&km.centroids, &rotation),
        grouping: Grouping::cut(
            &km.centroids,
            vec![km.centroids.len()],
            metric,
        ),
        lists: vec![Vec::new(); km.centroids.len()],
        codes: Vec::new(),
        rnorm: Vec::new(),
        dot: Vec::new(),
        rc: Vec::new(),
        metric,
        seed,
    };
    let mut scratch = EncodeScratch::default();
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    for (row, v) in vectors.iter().enumerate() {
        let cluster = km.assign(v, metric);
        f.lists[cluster].push(row as u32);
        let x = in_index_space(metric, v.to_vec());
        rabitq::encode_into(
            &rotation,
            &x,
            &km.centroids[cluster],
            &mut scratch,
            &mut code,
        );
        code.bits.iter().for_each(|w| {
            f.codes.extend_from_slice(&w.to_le_bytes())
        });
        f.rnorm.push(code.rnorm);
        f.dot.push(code.dot);
        f.rc.push(code.rc);
    }
    f.vectors = vectors;

    f
}

fn mixture_fixture(
    dim: usize,
    rows: usize,
    n_lists: u32,
    metric: Metric,
) -> Fixture {
    let data =
        tk::mixture(&spec(dim, 20), rows, 100, 0xDA7A + dim as u64);

    fixture_of(data.vectors, data.queries, n_lists, metric)
}

/// Row `r`'s TID: TID order is row order.
fn tid(r: u32) -> Tid {
    (r, 1)
}

/// A fixture's lists as the pages a build writes, rows in order.
struct MemPages {
    counts: Vec<u32>,
    pages: Vec<Vec<Vec<u8>>>,
}

impl MemPages {
    fn of(f: &Fixture) -> MemPages {
        let code_bytes = f.codes.len() / f.vectors.len();
        let capacity =
            list_entries_per_page(Format::CURRENT, code_bytes, false);
        let pages = f
            .lists
            .iter()
            .map(|rows| {
                rows.chunks(capacity)
                    .map(|chunk| {
                        let mut body = ListBody::with_capacity(
                            &Geometry::new(
                                Format::CURRENT,
                                code_bytes,
                                false,
                            ),
                            chunk.len(),
                        );
                        for &r in chunk {
                            let at = r as usize;
                            body.push(&ListRecord {
                                code: Cow::Borrowed(
                                    &f.codes[at * code_bytes
                                        ..(at + 1) * code_bytes],
                                ),
                                rnorm: f.rnorm[at],
                                dot: f.dot[at],
                                rc: f.rc[at],
                                tid: tid(r),
                                fval: 0,
                                fnull: false,
                            });
                        }
                        body.finish(INVALID_BLOCK, 1)
                    })
                    .collect()
            })
            .collect();

        MemPages {
            counts: f.lists.iter().map(|l| l.len() as u32).collect(),
            pages,
        }
    }
}

impl ListPages for MemPages {
    fn count(
        &self,
        list: u32,
    ) -> u32 {
        self.pages[list as usize].len() as u32
    }

    fn read(
        &self,
        list: u32,
        page: u32,
        out: &mut Vec<u8>,
    ) {
        out.extend_from_slice(
            &self.pages[list as usize][page as usize],
        );
    }

    fn corrupt(
        &self,
        list: u32,
        page: Option<u32>,
        problem: &str,
    ) -> ! {
        panic!("corrupt list {list}, page {page:?}: {problem}")
    }
}

fn built_of<'a>(
    f: &'a Fixture,
    pages: &'a MemPages,
) -> Built<'a> {
    Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: f.vectors[0].len(),
        has_filter: false,
        centroids: &f.centroids,
        grouping: &f.grouping,
        counts: &pages.counts,
        pages,
    }
}

fn refs_of(f: &Fixture) -> Vec<&[f32]> {
    f.vectors.iter().map(Vec::as_slice).collect()
}

/// Each row's list.
fn list_of(f: &Fixture) -> Vec<u32> {
    let mut of = vec![0; f.vectors.len()];
    for (l, rows) in f.lists.iter().enumerate() {
        for &r in rows {
            of[r as usize] = l as u32;
        }
    }

    of
}

/// The queries of sample rows, each left out of its own search.
fn row_queries<'a>(
    refs: &[&'a [f32]],
    sample: &[u32],
) -> Vec<Query<'a>> {
    sample
        .iter()
        .map(|&row| Query {
            vector: refs[row as usize],
            leave_out: Some(tid(row)),
        })
        .collect()
}

/// The exact pass over every row of `vectors` but `dead`, in rows'
/// order, a batch of 97 at a time; row `r` in list `lists[r]`.
fn truth_over(
    vectors: &[&[f32]],
    lists: &[u32],
    metric: Metric,
    queries: &[Query],
    workers: usize,
    dead: &[u32],
) -> Vec<Vec<Neighbour>> {
    let mut pass = ExactPass::new(metric, queries, workers);
    let live: Vec<u32> = (0..vectors.len() as u32)
        .filter(|r| !dead.contains(r))
        .collect();
    for chunk in live.chunks(97) {
        let batch: Vec<&[f32]> =
            chunk.iter().map(|&r| vectors[r as usize]).collect();
        let rows: Vec<(Tid, u32)> = chunk
            .iter()
            .map(|&r| (tid(r), lists[r as usize]))
            .collect();
        pass.feed(&batch, &rows);
    }

    pass.finish()
}

fn truth_of(
    f: &Fixture,
    queries: &[Query],
    workers: usize,
    dead: &[u32],
) -> Vec<Vec<Neighbour>> {
    truth_over(
        &refs_of(f),
        &list_of(f),
        f.metric,
        queries,
        workers,
        dead,
    )
}

/// The rows of each query's truth, every row in list 0.
fn exact_neighbours(
    vectors: &[&[f32]],
    metric: Metric,
    queries: &[Query],
    workers: usize,
) -> Vec<Vec<u32>> {
    let lists = vec![0; vectors.len()];

    truth_over(vectors, &lists, metric, queries, workers, &[])
        .into_iter()
        .map(|t| t.into_iter().map(|n| n.tid.0).collect())
        .collect()
}

fn run(
    f: &Fixture,
    queries: &[Query],
    target: f64,
    pinned_pool: Option<u32>,
    workers: usize,
    interrupt: &dyn Fn(),
) -> Outcome {
    let pages = MemPages::of(f);
    let truth = truth_of(f, queries, workers, &[]);

    calibrate(
        &built_of(f, &pages),
        &Settings {
            target,
            pinned_pool,
            workers,
        },
        queries,
        truth,
        interrupt,
    )
}

/// As a build calibrates on its rows.
fn calibrated(
    f: &Fixture,
    target: f64,
    pinned_pool: Option<u32>,
    workers: usize,
) -> Option<Outcome> {
    let refs = refs_of(f);
    let rows = refs.len();
    let sample = sample_rows(rows, sample_size(rows), f.seed);
    let queries = row_queries(&refs, &sample);

    Some(run(f, &queries, target, pinned_pool, workers, &|| {}))
}

/// The rows within `query`'s tenth distance, ties included, but
/// `skip` and `not_truth`.
fn brute_neighbours(
    vectors: &[Vec<f32>],
    metric: Metric,
    query: &[f32],
    skip: Option<u32>,
    not_truth: &[u32],
) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = vectors
        .iter()
        .enumerate()
        .filter(|(j, _)| {
            Some(*j as u32) != skip
                && !not_truth.contains(&(*j as u32))
        })
        .map(|(j, v)| (exact_distance(metric, query, v), j as u32))
        .collect();
    all.sort_by(|a, b| nan_last(a.0, b.0).then(a.1.cmp(&b.1)));
    all.truncate(TRUTH_KEPT);
    let tenth = all[TOP_K - 1].0;
    let mut rows: Vec<u32> = all
        .iter()
        .filter(|(d, _)| nan_last(*d, tenth).is_le())
        .map(|&(_, j)| j)
        .collect();
    rows.sort_unstable();

    rows
}

fn naive_hits(
    f: &Fixture,
    query: &[f32],
    skip: Option<u32>,
    nprobe: usize,
    pool: usize,
) -> usize {
    naive_hits_without(f, query, skip, nprobe, pool, &[])
}

/// [`naive_hits`] with `not_truth` candidates but never true
/// neighbours (dead rows).
fn naive_hits_without(
    f: &Fixture,
    query: &[f32],
    skip: Option<u32>,
    nprobe: usize,
    pool: usize,
    not_truth: &[u32],
) -> usize {
    let rotation = Rotation::new(f.seed, query.len());
    let q = in_index_space(f.metric, query.to_vec());
    let ptq = rotation.apply(&q);
    let mut ranked: Vec<(usize, f32)> = f
        .centroids
        .iter()
        .enumerate()
        .filter(|(l, _)| !f.lists[*l].is_empty())
        .map(|(l, c)| (l, exact_distance(f.metric, query, c)))
        .collect();
    ranked.sort_by(|a, b| nan_last(a.1, b.1));
    let code_bytes = rotation.padded() / 8;
    let mut cands: Vec<(f32, u32)> = Vec::new();
    for &(list, _) in ranked.iter().take(nprobe) {
        let centroid = &f.centroids[list];
        let prep = rabitq::prepare_query(
            f.metric,
            &q,
            &ptq,
            centroid,
            &f.rotated[list],
            f.seed,
            list as u32,
        );
        for &row in &f.lists[list] {
            if Some(row) == skip {
                continue;
            }
            let at = row as usize;
            let bits = f.codes
                [at * code_bytes..(at + 1) * code_bytes]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|w| u64::from_le_bytes(*w))
                .collect();
            let code = Code {
                bits,
                rnorm: f.rnorm[at],
                dot: f.dot[at],
                rc: f.rc[at],
            };
            let (est, _) = rabitq::estimate(&prep, &code);
            cands.push((
                rabitq::key(f.metric, &prep, &code, est),
                row,
            ));
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    cands.truncate(pool);
    let truth = brute_neighbours(
        &f.vectors, f.metric, query, skip, not_truth,
    );

    cands
        .iter()
        .filter(|(_, r)| truth.binary_search(r).is_ok())
        .count()
        .min(TOP_K)
}

#[test]
fn exact_pass_fed_in_uneven_batches_equals_the_one_shot_pass() {
    let mut rng = tk::Rng::new(11);
    let vectors: Vec<Vec<f32>> = (0..900)
        .map(|_| (0..6).map(|_| rng.below(4) as f32).collect())
        .collect();
    let refs: Vec<&[f32]> =
        vectors.iter().map(Vec::as_slice).collect();
    let rows: Vec<(Tid, u32)> =
        (0..900u32).map(|r| (tid(r), r % 7)).collect();
    let queries = row_queries(&refs, &sample_rows(refs.len(), 40, 5));

    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let mut whole = ExactPass::new(metric, &queries, 1);
        whole.feed(&refs, &rows);
        let want = whole.finish();
        for workers in [0, 1, 3] {
            let mut pass = ExactPass::new(metric, &queries, workers);
            let mut at = 0;
            let sizes = [1, 7, 0, 300, 2]
                .into_iter()
                .chain(std::iter::repeat(97));
            // Batches in reverse: any order gives the same truth.
            let mut batches = Vec::new();
            for size in sizes {
                let end = (at + size).min(refs.len());
                batches.push(at..end);
                at = end;
                if at == refs.len() {
                    break;
                }
            }
            for b in batches.into_iter().rev() {
                pass.feed(&refs[b.clone()], &rows[b]);
            }
            assert_eq!(
                pass.finish(),
                want,
                "{metric:?}, {workers} workers"
            );
        }
    }
}

/// Vectors of `dim` components around `centre`, `spread` wide.
fn spread_rows(
    rng: &mut tk::Rng,
    rows: usize,
    dim: usize,
    centre: f32,
    spread: f32,
) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    let unit = rng.below(1 << 20) as f32
                        / (1 << 19) as f32
                        - 1.0;
                    centre + spread * unit
                })
                .collect()
        })
        .collect()
}

/// Rows whose keys say little or nothing: far from the origin, so
/// close that rounding orders them, with products that underflow or
/// overflow, zero, and one of each among the others. At lengths with
/// and without a tail, and rows and queries that fill no tile.
#[test]
fn screened_neighbours_equal_a_brute_force_ranking_where_keys_fail() {
    let mut rng = tk::Rng::new(23);

    for dim in [1usize, 3, 8, 45] {
        let shapes = [
            (0.0, 1.0),
            (1e3, 1.0),
            (1.0, 1e-6),
            (0.0, 1e-18),
            (0.0, 1e-21),
            (0.0, 1e-23),
            (0.0, 1e18),
            (0.0, 3e38),
            (0.0, 0.0),
        ];
        let mut sets: Vec<Vec<Vec<f32>>> = shapes
            .iter()
            .map(|&(centre, spread)| {
                spread_rows(&mut rng, 211, dim, centre, spread)
            })
            .collect();
        let mixed = (0..211)
            .map(|i| sets[i % sets.len()][i].clone())
            .collect();
        sets.push(mixed);
        for (set, vectors) in sets.iter().enumerate() {
            let refs: Vec<&[f32]> =
                vectors.iter().map(Vec::as_slice).collect();
            let sample = sample_rows(refs.len(), 50, 3);
            let queries = row_queries(&refs, &sample);
            for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
                let got =
                    exact_neighbours(&refs, metric, &queries, 1);
                for (got, &s) in got.iter().zip(&sample) {
                    let want = brute_neighbours(
                        vectors,
                        metric,
                        refs[s as usize],
                        Some(s),
                        &[],
                    );
                    assert_eq!(
                        *got, want,
                        "{metric:?}, dim {dim}, set {set}, row {s}"
                    );
                }
            }
        }
    }
}

/// Fails where the bound of a pair of `vectors` is above the key of
/// its exact distance.
fn check_bounds(
    metric: Metric,
    vectors: &[Vec<f32>],
) {
    let refs: Vec<&[f32]> =
        vectors.iter().map(Vec::as_slice).collect();
    let queries = external_queries(&refs);
    let screen = Screen::new(metric, &queries);

    screen.bounds(&refs, |i, bounds| {
        for (q, &bound) in bounds.iter().enumerate() {
            let d = exact_distance(metric, refs[q], refs[i]);
            let above = bound > screen.key(d);
            assert!(
                !above,
                "{metric:?}, dim {}, {q} to {i}: {bound} above {d}",
                refs[i].len()
            );
        }
    });
}

/// Each vector against each of any other scale.
#[test]
fn a_bound_is_at_most_the_exact_distance() {
    let mut rng = tk::Rng::new(29);

    for dim in [1usize, 7, 64, 768] {
        let mut vectors = vec![vec![0.0; dim]];
        for exponent in (-44..=38).step_by(2) {
            let scale = 10f32.powi(exponent);
            let mut row = spread_rows(&mut rng, 1, dim, 0.0, scale);
            // Parallel and near it, where cancellation is worst.
            row.push(row[0].iter().map(|x| -x).collect());
            row.push(row[0].iter().map(|x| x * 1.000_001).collect());
            vectors.append(&mut row);
        }
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            check_bounds(metric, &vectors);
        }
    }
}

/// Equal components round one way, so the error grows with the
/// length: a margin that did not would be too small here.
#[test]
fn a_bound_allows_for_the_rounding_of_long_vectors() {
    for dim in [4_096usize, 16_000] {
        let vectors: Vec<Vec<f32>> = (1..200)
            .step_by(6)
            .map(|k| vec![k as f32 * 0.0137 + 0.1; dim])
            .collect();
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            check_bounds(metric, &vectors);
        }
    }
}

/// Opposite vectors whose squared distance, or product, is
/// `f32::MAX` but for rounding: the bound's sums may overflow where
/// the exact distance's do not.
#[test]
fn an_overflowing_bound_screens_nothing() {
    let mut rng = tk::Rng::new(37);

    for dim in [1_536usize, 2_000, 4_000] {
        for step in 0..60 {
            let unit = spread_rows(&mut rng, 1, dim, 0.0, 1.0);
            let square: f64 =
                unit[0].iter().map(|&x| f64::from(x).powi(2)).sum();
            let near = 1.0 - f64::from(step % 12 - 4) * 1e-7;
            for (metric, shares) in
                [(Metric::L2, 4.0), (Metric::Ip, 1.0)]
            {
                let scale = (f64::from(f32::MAX) * near
                    / (shares * square))
                    .sqrt();
                let row: Vec<f32> = unit[0]
                    .iter()
                    .map(|&x| (f64::from(x) * scale) as f32)
                    .collect();
                let opposite = row.iter().map(|x| -x).collect();
                check_bounds(metric, &[row, opposite]);
            }
        }
    }
}

/// Few pairs are ranked, whether the rows come in one batch or in
/// many, each held to those before it.
#[test]
fn the_exact_pass_ranks_few_pairs() {
    let mut rng = tk::Rng::new(31);
    let vectors = spread_rows(&mut rng, 4_000, 16, 0.0, 1.0);
    let refs: Vec<&[f32]> =
        vectors.iter().map(Vec::as_slice).collect();
    let rows: Vec<(Tid, u32)> =
        (0..4_000).map(|r| (tid(r), 0)).collect();
    let queries = row_queries(&refs, &sample_rows(4_000, 50, 5));

    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        for size in [4_000, 97] {
            RANKED.set(0);
            let mut pass = ExactPass::new(metric, &queries, 1);
            for (batch, rows) in
                refs.chunks(size).zip(rows.chunks(size))
            {
                pass.feed(batch, rows);
            }
            let each = RANKED.get() / queries.len();
            // In random order 10 (1 + ln(4,000 / 10)), or 70 in
            // all. Not held to the batches before it, each batch
            // of 97 would rank 33.
            assert!(
                (TOP_K..140).contains(&each),
                "{metric:?}: {each} rows a query, {size} a batch"
            );
        }
    }
}

#[test]
fn exact_neighbours_equal_a_brute_force_ranking_with_ties_for_any_worker_count()
 {
    let mut rng = tk::Rng::new(7);

    for (rows, dims, values) in
        [(700usize, 5usize, 3usize), (600, 12, 40)]
    {
        let vectors: Vec<Vec<f32>> = (0..rows)
            .map(|_| {
                (0..dims).map(|_| rng.below(values) as f32).collect()
            })
            .collect();
        let refs: Vec<&[f32]> =
            vectors.iter().map(Vec::as_slice).collect();
        let sample = sample_rows(rows, 50, 3);
        let queries = row_queries(&refs, &sample);
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let want: Vec<Vec<u32>> = sample
                .iter()
                .map(|&s| {
                    brute_neighbours(
                        &vectors,
                        metric,
                        &vectors[s as usize],
                        Some(s),
                        &[],
                    )
                })
                .collect();
            for workers in [0, 1, 3, 8] {
                let got = exact_neighbours(
                    &refs, metric, &queries, workers,
                );
                assert_eq!(
                    got, want,
                    "{metric:?}, {rows} rows, {workers} workers"
                );
            }
        }
    }
}

#[test]
fn the_calibrated_recall_is_what_a_naive_scan_of_the_same_sample_gets_through_the_public_estimator()
 {
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let f = mixture_fixture(32, 1500, 40, metric);
        let outcome = calibrated(&f, 0.95, None, 3)
            .expect("1,500 rows are calibrated");
        assert_eq!(outcome.samples as usize, sample_size(1500));
        let sample = sample_rows(
            f.vectors.len(),
            outcome.samples as usize,
            f.seed,
        );
        let (nprobe, pool) =
            (outcome.nprobe as usize, outcome.pool as usize);
        let hits: usize = sample
            .iter()
            .map(|&s| {
                naive_hits(
                    &f,
                    &f.vectors[s as usize],
                    Some(s),
                    nprobe,
                    pool,
                )
            })
            .sum();
        assert_eq!(
            outcome.recall,
            hits as f64 / (TOP_K * sample.len()) as f64,
            "{metric:?}: {outcome:?}"
        );
    }
}

/// Every query's hits at every probe count, scanned up and then
/// down, and every pool, against [`naive_hits_without`]; `dead`
/// rows are candidates but not in the truth.
fn assert_sweep_is_naive(
    f: &Fixture,
    dead: &[u32],
    pools: &[u32],
) -> usize {
    let refs = refs_of(f);
    let pages = MemPages::of(f);
    let built = built_of(f, &pages);
    let sample: Vec<u32> =
        sample_rows(refs.len(), MIN_SAMPLES, f.seed)
            .into_iter()
            .filter(|r| !dead.contains(r))
            .collect();
    let queries = row_queries(&refs, &sample);
    let truth = truth_of(f, &queries, 2, dead);
    let lists = f.lists.iter().filter(|l| !l.is_empty()).count();
    assert!(lists > 3, "{lists} lists take one span");
    // One jump to every list, a place and a few places at a time,
    // counts what scanning them all at once does.
    let neighbours: usize = truth.iter().map(Vec::len).sum();
    let place_bytes = queries.len() * size_of::<Pair>()
        + neighbours * size_of::<u32>();
    for span_bytes in [1, 3 * place_bytes] {
        let [mut whole, mut spans] =
            [SPAN_BYTES, span_bytes].map(|b| {
                let mut sweep = Sweep::new(
                    &built,
                    &queries,
                    truth.clone(),
                    pools,
                    3,
                    ROUND_BYTES,
                    &|| {},
                );
                sweep.span_bytes = b;
                sweep
            });
        whole.scan_to(lists);
        spans.scan_to(lists);
        for (a, b) in whole.states.iter().zip(&spans.states) {
            assert_eq!((&a.run, &a.reach), (&b.run, &b.reach));
            assert_eq!((a.scanned, b.scanned), (lists, lists));
            // What the last span took, 1 or at most 3 places.
            assert!(b.before.capacity() <= 3 * b.truth.len());
        }
    }
    let mut sweep = Sweep::new(
        &built,
        &queries,
        truth,
        pools,
        3,
        ROUND_BYTES,
        &|| {},
    );
    let up: Vec<usize> = (1..=lists).collect();
    let mut imperfect = 0;
    for nprobe in up.iter().copied().chain(up.iter().rev().copied()) {
        let stats = sweep.stats(nprobe, pools);
        for (q, &row) in sample.iter().enumerate() {
            for &pool in pools {
                let naive = naive_hits_without(
                    f,
                    &f.vectors[row as usize],
                    Some(row),
                    nprobe,
                    pool as usize,
                    dead,
                );
                assert_eq!(
                    usize::from(sweep.states[q].hits(nprobe, pool)),
                    naive,
                    "row {row}, {nprobe} lists, pool {pool}"
                );
                imperfect += usize::from(naive < TOP_K);
            }
        }
        assert_eq!(stats.len(), pools.len());
    }

    imperfect
}

#[test]
fn a_resumed_scan_gets_the_hits_of_a_naive_scan_at_every_probe_count_and_pool()
 {
    let weak = MixtureSpec {
        noise_norm: 2.0,
        ..spec(32, 40)
    };
    let data = tk::mixture(&weak, 1_200, 0, 0x5CA7);
    let f = fixture_of(data.vectors, Vec::new(), 35, Metric::L2);
    let imperfect =
        assert_sweep_is_naive(&f, &[], &[10, 12, 100, 300]);
    assert!(
        imperfect > 10,
        "premise: the settings differ in recall ({imperfect} \
         misses)"
    );
}

/// Far from the origin for their width, the lists' rotated centroids
/// are off by enough to change what a scan finds: calibration counts
/// with them as a scan reads them.
#[test]
fn calibration_reads_a_rotated_centroid_as_a_scan_does() {
    let weak = MixtureSpec {
        noise_norm: 2.0,
        ..spec(32, 40)
    };
    let mut data = tk::mixture(&weak, 1_200, 0, 0x5CA8);
    data.vectors
        .iter_mut()
        .flatten()
        .for_each(|x| *x += 1_000.0);
    let mut f = fixture_of(data.vectors, Vec::new(), 35, Metric::L2);

    assert_sweep_is_naive(&f, &[], &[10, 12, 100]);

    let found = |f: &Fixture| -> Vec<usize> {
        (0..1_200)
            .step_by(24)
            .map(|row| {
                let query = &f.vectors[row as usize];

                naive_hits(f, query, Some(row), 35, 12)
            })
            .collect()
    };
    let as_read = found(&f);
    let rotation = Rotation::new(f.seed, 32);
    f.rotated =
        f.centroids.iter().map(|c| rotation.apply(c)).collect();
    assert_ne!(found(&f), as_read, "premise: the rounding matters");
}

/// A dead row is scanned and ranked as any other, but no query's
/// true neighbour.
#[test]
fn a_dead_row_is_a_candidate_but_never_a_neighbour() {
    for metric in [Metric::L2, Metric::Cosine] {
        let f = mixture_fixture(32, 1_200, 35, metric);
        let dead: Vec<u32> = (0..1_200).step_by(5).collect();
        let imperfect =
            assert_sweep_is_naive(&f, &dead, &[10, 12, 100, 300]);
        assert!(imperfect > 0, "{metric:?}: premise ({imperfect})");
    }
}

#[test]
fn the_outcome_is_the_same_for_every_worker_count() {
    let f = mixture_fixture(32, 1200, 35, Metric::L2);
    let serial = calibrated(&f, 0.95, None, 0).expect("calibrated");
    for workers in [1, 2, 5, 16] {
        assert_eq!(
            calibrated(&f, 0.95, None, workers),
            Some(serial),
            "workers = {workers}"
        );
    }
    let pinned =
        calibrated(&f, 0.95, Some(300), 0).expect("calibrated");
    assert_eq!(pinned.pool, 300);
    assert_eq!(calibrated(&f, 0.95, Some(300), 4), Some(pinned));
}

#[test]
fn a_clustered_set_reaches_the_target_on_the_sample_and_on_fresh_queries_for_less_than_the_fallback()
 {
    for metric in [Metric::L2, Metric::Cosine] {
        let f = mixture_fixture(32, 2000, 45, metric);
        let outcome =
            calibrated(&f, 0.95, None, 2).expect("calibrated");
        assert!(
            outcome.reached && outcome.recall >= 0.95,
            "{metric:?}: {outcome:?}"
        );
        let per_list = 2000.0 / 45.0;
        let fallback = pair_cost(fallback_nprobe(45), 1000, per_list);
        assert!(
            pair_cost(outcome.nprobe, outcome.pool, per_list)
                < fallback
        );
        let (nprobe, pool) =
            (outcome.nprobe as usize, outcome.pool as usize);
        let hits: usize = f
            .queries
            .iter()
            .map(|q| naive_hits(&f, q, None, nprobe, pool))
            .sum();
        let fresh = hits as f64 / (TOP_K * f.queries.len()) as f64;
        assert!(
            fresh >= 0.93,
            "{metric:?}: fresh queries {fresh}, sample {}",
            outcome.recall
        );
    }
}

#[test]
fn exact_duplicates_count_as_neighbours_instead_of_making_the_target_unreachable()
 {
    let base = tk::mixture(&spec(16, 5), 20, 0, 0xD0).vectors;
    let vectors: Vec<Vec<f32>> =
        (0..600).map(|i| base[i % 20].clone()).collect();
    let f = fixture_of(vectors, Vec::new(), 12, Metric::L2);
    let outcome = calibrated(&f, 0.95, None, 2).expect("calibrated");
    assert!(outcome.reached && outcome.recall == 1.0, "{outcome:?}");
}

#[test]
fn vectors_whose_square_overflows_do_not_break_the_calibration() {
    let mut vectors = tk::mixture(&spec(16, 5), 700, 0, 0x0F).vectors;
    for v in vectors.iter_mut().step_by(25) {
        v.iter_mut().for_each(|x| *x *= 1e20);
    }
    let f = fixture_of(vectors, Vec::new(), 20, Metric::L2);
    assert!(calibrated(&f, 0.95, None, 2).is_some());
}

/// A NaN with its sign bit set (x86's default NaN) or without
/// (aarch64's).
fn nan(negative: bool) -> f32 {
    f32::from_bits(if negative {
        0xFFC0_0000
    } else {
        0x7FC0_0000
    })
}

/// As the scan's own ranking (`Directory::ranked`).
#[test]
fn a_list_at_a_nan_distance_is_probed_last_whatever_its_sign() {
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        for negative in [false, true] {
            let mut f = mixture_fixture(16, 700, 20, metric);
            f.centroids[3].fill(nan(negative));
            let pages = MemPages::of(&f);
            let built = built_of(&f, &pages);
            let refs = refs_of(&f);
            let queries = row_queries(&refs, &[0]);
            let sweep = Sweep::new(
                &built,
                &queries,
                vec![Vec::new()],
                &[100],
                1,
                ROUND_BYTES,
                &|| {},
            );
            assert_eq!(
                sweep.states[0].ranked.last(),
                Some(&3),
                "{metric:?}"
            );
        }
    }
}

/// `total_cmp` puts a NaN with the sign bit set before every
/// number: the truth must rank it last, as the scan does, or an
/// overflowing row is the true neighbour of every sample query.
#[test]
fn the_truth_ranks_a_nan_after_every_number_whatever_its_sign() {
    let mut nearest = Nearest::default();
    let finite = |row: u32| (row as f32, row);
    let mut offers: Vec<(f32, u32)> = (0..40).map(finite).collect();
    offers.push((f32::NEG_INFINITY, 40));
    offers.push((f32::INFINITY, 41));
    offers.extend((42..45).map(|row| (nan(true), row)));
    offers.extend((45..48).map(|row| (nan(false), row)));
    let mut rng = tk::Rng::new(0x4A4);
    let rows_of = |n: &Nearest| -> Vec<u32> {
        n.kept.iter().map(|e| e.1.0).collect()
    };
    for round in 0..20 {
        // Any order of arrival gives the same answer.
        for i in (1..offers.len()).rev() {
            offers.swap(i, rng.below(i + 1));
        }
        nearest = Nearest::default();
        offers
            .iter()
            .for_each(|&(d, row)| nearest.offer(d, tid(row), 0));
        let want: Vec<u32> =
            std::iter::once(40).chain(0..=30).collect();
        assert_eq!(rows_of(&nearest), want, "round {round}");
        assert!(
            nearest.kept.iter().all(|e| !e.0.is_nan()),
            "round {round}"
        );
    }
    // The tenth is the 8.0 of row 8: the infinity below it and
    // rows 0..=8 are the neighbours.
    let rows: Vec<u32> =
        nearest.neighbours().iter().map(|n| n.tid.0).collect();
    assert_eq!(rows, [0, 1, 2, 3, 4, 5, 6, 7, 8, 40]);

    // With fewer numbers than the cap the NaNs follow them, a
    // negative one before a positive.
    let mut few = Nearest::default();
    for (d, row) in [
        (nan(false), 3),
        (1.0, 0),
        (nan(true), 2),
        (f32::INFINITY, 1),
    ] {
        few.offer(d, tid(row), 0);
    }
    assert_eq!(rows_of(&few), [0, 1, 2, 3]);
}

/// Rows whose distance to every query is a NaN of either sign
/// (appended, so the other rows keep their numbers) are
/// nobody's neighbours: the truth is what it is without them, for
/// every metric. The NaN comes from the components, so its sign
/// is the one built here (the inner product's key is the
/// negated dot product, which flips it).
#[test]
fn rows_with_a_nan_distance_are_nobodys_neighbours_whatever_its_sign()
{
    let clean = tk::mixture(&spec(16, 5), 400, 0, 0x6C).vectors;
    let clean_refs: Vec<&[f32]> =
        clean.iter().map(Vec::as_slice).collect();
    let sample = sample_rows(clean.len(), 40, 3);
    let mut wrong = Vec::new();
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let queries = row_queries(&clean_refs, &sample);
        let want = exact_neighbours(&clean_refs, metric, &queries, 2);
        for negative in [false, true] {
            let component = nan(negative != (metric == Metric::Ip));
            let mut vectors = clean.clone();
            vectors.extend((0..12).map(|_| vec![component; 16]));
            let refs: Vec<&[f32]> =
                vectors.iter().map(Vec::as_slice).collect();
            let d = exact_distance(
                metric,
                &vectors[0],
                &vectors[clean.len()],
            );
            assert!(
                d.is_nan() && d.is_sign_negative() == negative,
                "{metric:?}: premise, a distance that is a NaN \
                 of the sign asked for: {d:?}"
            );
            for workers in [0, 3] {
                let got = exact_neighbours(
                    &refs, metric, &queries, workers,
                );
                if got != want {
                    wrong.push(format!(
                        "{metric:?}, negative NaN {negative}, \
                         {workers} workers"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "NaN rows became neighbours: {wrong:?}"
    );
}

#[test]
fn the_interrupt_hook_runs_between_levels() {
    let f = mixture_fixture(16, 800, 28, Metric::L2);
    let refs = refs_of(&f);
    let sample =
        sample_rows(refs.len(), sample_size(refs.len()), f.seed);
    let queries = row_queries(&refs, &sample);
    let calls = std::cell::Cell::new(0u32);
    run(&f, &queries, 0.95, None, 2, &|| calls.set(calls.get() + 1));
    // One a level searched at least.
    assert!(calls.get() >= 1, "{} calls", calls.get());
}

/// Pages that record the most bytes a caller held at a read.
struct HeldPages {
    pages: MemPages,
    most: std::cell::Cell<usize>,
}

impl ListPages for HeldPages {
    fn count(
        &self,
        list: u32,
    ) -> u32 {
        self.pages.count(list)
    }

    fn read(
        &self,
        list: u32,
        page: u32,
        out: &mut Vec<u8>,
    ) {
        self.most.set(self.most.get().max(out.len()));
        self.pages.read(list, page, out);
    }

    fn corrupt(
        &self,
        list: u32,
        page: Option<u32>,
        problem: &str,
    ) -> ! {
        self.pages.corrupt(list, page, problem)
    }
}

/// A list longer than a round is scored a round at a time: never
/// held whole, interruptible within, and counted the same.
#[test]
fn a_list_longer_than_a_round_is_scored_in_rounds() {
    let f = mixture_fixture(32, 1_200, 1, Metric::L2);
    let pages = HeldPages {
        pages: MemPages::of(&f),
        most: std::cell::Cell::new(0),
    };
    let list_pages = pages.count(0);
    assert_eq!(f.lists.len(), 1, "premise: one list");
    assert!(list_pages > 3, "premise: {list_pages} pages");
    let built = Built {
        pages: &pages,
        ..built_of(&f, &pages.pages)
    };
    let refs = refs_of(&f);
    let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
    let queries = row_queries(&refs, &sample);
    let truth = truth_of(&f, &queries, 2, &[]);
    let calls = std::cell::Cell::new(0);
    let interrupt = || calls.set(calls.get() + 1);
    let pools = [10, 12, 100];
    let scan = |round_bytes: usize| {
        pages.most.set(0);
        calls.set(0);
        let mut sweep = Sweep::new(
            &built,
            &queries,
            truth.clone(),
            &pools,
            2,
            round_bytes,
            &interrupt,
        );
        sweep.scan_to(1);
        let counts: Vec<_> = sweep
            .states
            .into_iter()
            .map(|s| (s.run, s.reach))
            .collect();
        (counts, pages.most.get(), calls.get())
    };
    let (whole, _, _) = scan(ROUND_BYTES);
    // A page fills a round: nothing is held at the next read.
    let (split, most, interrupts) = scan(1);
    assert_eq!(whole, split);
    assert_eq!(most, 0);
    // The keying pass and the counting pass, once a page.
    assert_eq!(interrupts, 2 * list_pages);
}

/// A neighbour whose row is on none of its list's pages is a corrupt
/// page, not a miss.
#[test]
#[should_panic(expected = "a row the build wrote is missing")]
fn a_neighbour_missing_from_its_pages_is_corrupt() {
    let f = mixture_fixture(16, 700, 20, Metric::L2);
    let pages = MemPages::of(&f);
    let built = built_of(&f, &pages);
    let refs = refs_of(&f);
    let queries = row_queries(&refs, &[0]);
    let list = f.lists.iter().position(|l| !l.is_empty());
    let gone = Neighbour {
        tid: tid(700),
        list: list.expect("a list with rows") as u32,
    };
    Sweep::new(
        &built,
        &queries,
        vec![vec![gone]],
        &[100],
        1,
        ROUND_BYTES,
        &|| {},
    );
}

/// `f` with `row` removed and the rows after it moved up by one.
fn without_row(
    f: &Fixture,
    row: u32,
) -> Fixture {
    let code_bytes = f.codes.len() / f.vectors.len();
    let at = row as usize;
    let mut codes = f.codes.clone();
    codes.drain(at * code_bytes..(at + 1) * code_bytes);
    let drop_row = |v: &Vec<f32>| {
        let mut v = v.clone();
        v.remove(at);
        v
    };
    let mut vectors = f.vectors.clone();
    vectors.remove(at);

    Fixture {
        vectors,
        queries: Vec::new(),
        centroids: f.centroids.clone(),
        rotated: f.rotated.clone(),
        grouping: Grouping::cut(
            &f.centroids,
            f.grouping.sizes.clone(),
            f.metric,
        ),
        lists: f
            .lists
            .iter()
            .map(|list| {
                list.iter()
                    .filter(|&&r| r != row)
                    .map(|&r| {
                        if r > row {
                            r - 1
                        } else {
                            r
                        }
                    })
                    .collect()
            })
            .collect(),
        codes,
        rnorm: drop_row(&f.rnorm),
        dot: drop_row(&f.dot),
        rc: drop_row(&f.rc),
        metric: f.metric,
        seed: f.seed,
    }
}

#[test]
fn a_sample_row_is_neither_its_own_neighbour_nor_a_candidate() {
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let f = mixture_fixture(32, 1200, 35, metric);
        let refs = refs_of(&f);
        let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
        let queries = row_queries(&refs, &sample);
        let truth = truth_of(&f, &queries, 2, &[]);
        for (&row, truth) in sample.iter().zip(&truth) {
            assert!(
                truth.iter().all(|n| n.tid != tid(row)),
                "{metric:?}: row {row} in its own truth"
            );
            assert!(
                truth.len() >= TOP_K,
                "{metric:?}: row {row}: {truth:?}"
            );
        }
        // Every list probed, a pool of ten: a row that took a slot
        // of its own search would cost a hit.
        let pages = MemPages::of(&f);
        let built = built_of(&f, &pages);
        let mut sweep = Sweep::new(
            &built,
            &queries,
            truth,
            &[10],
            2,
            ROUND_BYTES,
            &|| {},
        );
        let all = f.centroids.len();
        sweep.scan_to(all);
        for (q, &row) in sample.iter().enumerate() {
            assert_eq!(
                usize::from(sweep.states[q].hits(all, 10)),
                naive_hits(
                    &f,
                    &f.vectors[row as usize],
                    Some(row),
                    all,
                    10
                ),
                "{metric:?}: row {row}"
            );
        }
    }
}

#[test]
fn a_row_left_out_reads_what_the_same_vector_reads_against_a_table_without_the_row()
 {
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let f = mixture_fixture(32, 1200, 35, metric);
        let refs = refs_of(&f);
        let pages = MemPages::of(&f);
        let built = built_of(&f, &pages);
        let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
        // pools of 10 and 12 notice a row that stays among the
        // candidates: it takes a slot
        let pools = [10u32, 12, 100, 300];
        let probe_counts = [1usize, 3, 8, 20, 35];
        let mut imperfect = 0;
        for &row in &sample {
            let held_out = without_row(&f, row);
            let held_pages = MemPages::of(&held_out);
            let held_built = built_of(&held_out, &held_pages);
            let inside = row_queries(&refs, &[row]);
            let outside = [Query {
                vector: &f.vectors[row as usize],
                leave_out: None,
            }];
            let truth_in = truth_of(&f, &inside, 2, &[]);
            let truth_out = truth_of(&held_out, &outside, 2, &[]);
            let shifted: Vec<Neighbour> = truth_in[0]
                .iter()
                .map(|n| Neighbour {
                    tid: if n.tid.0 > row {
                        tid(n.tid.0 - 1)
                    } else {
                        n.tid
                    },
                    list: n.list,
                })
                .collect();
            assert_eq!(
                shifted, truth_out[0],
                "{metric:?}: truth of row {row}"
            );
            let mut left_out = Sweep::new(
                &built,
                &inside,
                truth_in,
                &pools,
                1,
                ROUND_BYTES,
                &|| {},
            );
            let mut alone = Sweep::new(
                &held_built,
                &outside,
                truth_out,
                &pools,
                1,
                ROUND_BYTES,
                &|| {},
            );
            for nprobe in probe_counts {
                let a = left_out.stats(nprobe, &pools);
                let b = alone.stats(nprobe, &pools);
                assert_eq!(
                    a, b,
                    "{metric:?}: row {row}, {nprobe} lists"
                );
                imperfect += a
                    .iter()
                    .filter(|s| (s.sum as usize) < TOP_K)
                    .count();
            }
        }
        assert!(
            imperfect > 10,
            "{metric:?}: premise: the settings differ in recall \
             ({imperfect} misses)"
        );
    }
}

#[test]
fn the_goal_is_the_target_plus_the_offset_and_never_more_than_halfway_to_perfect_recall()
 {
    assert_eq!(CALIB_OFFSET, 0.01);
    for (target, want) in [
        (0.5, 0.51),
        (0.8, 0.81),
        (0.95, 0.96),
        (0.98, 0.99),
        (0.99, 0.995),
        (0.999, 0.9995),
    ] {
        assert!(
            (goal(target) - want).abs() < 1e-12,
            "{target}: {}",
            goal(target)
        );
    }
    for thousandth in 500..=999 {
        let target = f64::from(thousandth) / 1000.0;
        assert!(
            goal(target) > target && goal(target) < 1.0,
            "{target}"
        );
    }
    assert_eq!(
        Aim::of(0.95),
        Aim {
            goal: goal(0.95),
            floor: 0.95
        }
    );
}

#[test]
fn a_pair_that_reaches_the_target_but_not_the_offset_makes_way_for_one_that_does()
 {
    let recall = |nprobe: u32, _pool: u32| match nprobe {
        8 => 940,
        12 => 960,
        _ => 975,
    };
    let levels = [8, 12, 16, 25];
    let (without, _) =
        run_search_for(plain(0.95), &levels, &[100], 1000.0, recall);
    assert_eq!((without.nprobe, without.reached), (12, true));
    let (chosen, scanned) = run_search_for(
        Aim::of(0.95),
        &levels,
        &[100],
        1000.0,
        recall,
    );
    assert_eq!(
        (chosen.nprobe, chosen.level, chosen.reached, chosen.held_to),
        (16, 2, true, Some(goal(0.95)))
    );
    assert_eq!(
        scanned,
        [8, 12, 16],
        "25 lists cannot cost less than 16"
    );
    assert!(chosen.stats.lower_bound() >= goal(0.95));
}

#[test]
fn with_no_pair_at_the_goal_the_cheapest_at_the_target_wins_after_every_level()
 {
    let recall = |nprobe: u32, pool: u32| match (nprobe, pool) {
        (8, _) => 940,
        (12, 100) => 960,
        _ => 962,
    };
    let levels = [8, 12, 16, 25];
    let (chosen, scanned) = run_search_for(
        Aim::of(0.95),
        &levels,
        &[100, 200],
        1000.0,
        recall,
    );
    assert_eq!(
        (chosen.nprobe, chosen.pool, chosen.reached, chosen.held_to),
        (12, 100, true, Some(0.95))
    );
    assert_eq!(chosen.level, 1);
    assert_eq!(
        scanned, levels,
        "no pair at the goal: no level may be skipped"
    );
}

#[test]
fn a_target_nothing_reaches_stays_a_best_effort_with_the_offset_too()
{
    let recall = |nprobe: u32, _pool: u32| {
        if nprobe >= 16 {
            900
        } else {
            800
        }
    };
    let (chosen, scanned) = run_search_for(
        Aim::of(0.95),
        &[8, 12, 16, 25],
        &[100],
        1000.0,
        recall,
    );
    assert_eq!(
        (chosen.nprobe, chosen.reached, chosen.held_to),
        (16, false, None)
    );
    assert_eq!(scanned.len(), 4);
}

#[test]
fn refinement_finds_the_smallest_reaching_probe_count_of_a_bracket_in_at_most_four_probes()
 {
    let (reaching, missing) = (stats_at(980), stats_at(900));

    for (lo, hi) in
        [(8u32, 12u32), (12, 16), (16, 25), (25, 37), (37, 50)]
    {
        for first in lo + 1..=hi {
            let mut probed = Vec::new();
            let refined = refine(lo, hi, reaching, 0.95, |m| {
                probed.push(m);
                if m >= first {
                    reaching
                } else {
                    missing
                }
            });
            assert_eq!(
                refined.nprobe, first,
                "({lo}, {hi}], first reaching {first}: \
                 {probed:?}"
            );
            assert_eq!(refined.evaluations, probed.len());
            assert!(probed.len() <= REFINE_EVALUATIONS, "{probed:?}");
            assert!(
                probed.iter().all(|&m| lo < m && m < hi),
                "{probed:?}"
            );
            let mut distinct = probed.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), probed.len(), "{probed:?}");
        }
    }
}

#[test]
fn a_bracket_too_wide_for_four_probes_ends_within_a_sixteenth_of_its_width_of_the_smallest()
 {
    let (reaching, missing) = (stats_at(980), stats_at(900));

    for (lo, hi) in [(50u32, 75u32), (100, 150), (200, 300)] {
        for first in lo + 1..=hi {
            let refined = refine(lo, hi, reaching, 0.95, |m| {
                if m >= first {
                    reaching
                } else {
                    missing
                }
            });
            assert!(
                refined.nprobe >= first,
                "({lo}, {hi}], first {first}: {refined:?}"
            );
            assert!(
                refined.nprobe - first <= (hi - lo).div_ceil(16),
                "({lo}, {hi}], first {first}: {refined:?}"
            );
            assert!(refined.evaluations <= REFINE_EVALUATIONS);
        }
    }
}

#[test]
fn refinement_returns_a_count_it_saw_reach_even_when_recall_wobbles()
{
    let (reaching, missing) = (stats_at(980), stats_at(900));
    let wobble = |m: u32| (m * 7 + 3) % 5 < 2;

    for (lo, hi) in [(8u32, 12u32), (16, 25), (25, 37)] {
        let mut seen_reaching = vec![hi];
        let refined = refine(lo, hi, reaching, 0.95, |m| {
            if wobble(m) {
                seen_reaching.push(m);
                reaching
            } else {
                missing
            }
        });
        assert!(
            refined.evaluations >= 1,
            "({lo}, {hi}]: nothing probed"
        );
        assert!(
            seen_reaching.contains(&refined.nprobe),
            "({lo}, {hi}]: {refined:?}"
        );
        assert_eq!(
            refined.nprobe,
            *seen_reaching.iter().min().unwrap()
        );
    }
}

#[test]
fn refinement_holds_a_probe_count_to_the_margin_and_not_to_the_mean()
{
    let noisy = {
        let mut hits = vec![10u8; 88];
        hits.resize(100, 6);
        Stats::of_hits(&hits)
    };
    assert!(noisy.mean() >= 0.95 && noisy.lower_bound() < 0.95);
    let refined = refine(8, 12, stats_at(980), 0.95, |_| noisy);
    assert_eq!(refined.nprobe, 12, "no probe passed the margin");
    assert_eq!(refined.stats, stats_at(980));
    assert_eq!(
        refined.evaluations, 2,
        "10 and 11 were probed and rejected"
    );
}

#[test]
fn a_bracket_without_room_costs_no_probes() {
    let reaching = stats_at(980);

    for (lo, hi) in [(11u32, 12u32), (12, 12), (13, 12)] {
        let refined =
            refine(lo, hi, reaching, 0.95, |m| panic!("probed {m}"));
        assert_eq!((refined.nprobe, refined.evaluations), (hi, 0));
    }
}

#[test]
fn a_first_level_that_reaches_the_goal_is_kept_without_probes() {
    let f = mixture_fixture(32, 1500, 40, Metric::L2);
    let outcome = calibrated(&f, 0.5, None, 2).expect("calibrated");
    assert_eq!(
        (
            outcome.nprobe,
            outcome.refine_probes,
            outcome.levels_scanned
        ),
        (8, 0, 1),
        "{outcome:?}"
    );
}

#[test]
fn the_calibrated_probe_count_is_the_smallest_in_its_bracket_that_a_naive_scan_reaches()
 {
    // weak clusters: recall climbs slowly with the probe count,
    // so the grid steps cross the bar
    let weak = MixtureSpec {
        noise_norm: 2.0,
        ..spec(32, 40)
    };
    let data = tk::mixture(&weak, 1_200, 0, 0x5CA7);
    let f = fixture_of(data.vectors, Vec::new(), 35, Metric::L2);
    let sample = sample_rows(
        f.vectors.len(),
        sample_size(f.vectors.len()),
        f.seed,
    );
    let naive = |nprobe: usize| -> Stats {
        let hits: Vec<u8> = sample
            .iter()
            .map(|&s| {
                naive_hits(
                    &f,
                    &f.vectors[s as usize],
                    Some(s),
                    nprobe,
                    100,
                ) as u8
            })
            .collect();
        Stats::of_hits(&hits)
    };
    let levels = nprobe_levels(35);
    let bound: Vec<f64> = (0..=35)
        .map(|m| {
            if m == 0 {
                0.0
            } else {
                naive(m).lower_bound()
            }
        })
        .collect();
    // every grid step wide enough to bisect that gains at least
    // 0.02 and rises steadily: a bar in the middle of the
    // gain is crossed inside the step, and no earlier level
    // reaches it
    let mut brackets = 0;
    for pair in levels.windows(2) {
        let (lo, hi) = (pair[0] as usize, pair[1] as usize);
        let bar = (bound[lo] + bound[hi]) / 2.0;
        let rises = (lo..hi).all(|m| bound[m] <= bound[m + 1]);
        if hi - lo < 3
            || bound[hi] - bound[lo] < 0.02
            || bar > 0.98
            || !rises
        {
            continue;
        }
        let smallest = (lo + 1..=hi)
            .find(|&m| bound[m] >= bar)
            .expect("hi reaches");
        let outcome = calibrated(&f, bar - CALIB_OFFSET, None, 2)
            .expect("calibrated");
        assert_eq!(
            (outcome.nprobe as usize, outcome.pool, outcome.reached),
            (smallest, 100, true),
            "bracket ({lo}, {hi}], bar {bar}: {outcome:?}"
        );
        assert!(
            (usize::from(smallest < hi)..=REFINE_EVALUATIONS)
                .contains(&outcome.refine_probes),
            "bracket ({lo}, {hi}]: {outcome:?}"
        );
        assert_eq!(outcome.recall, naive(smallest).mean());
        brackets += 1;
    }
    assert!(
        brackets >= 2,
        "premise: {brackets} brackets in {bound:?}"
    );
}

#[test]
fn a_calibrated_pair_reaches_the_target_plus_the_offset_on_the_sample()
 {
    for metric in [Metric::L2, Metric::Cosine] {
        let f = mixture_fixture(32, 2000, 45, metric);
        let outcome =
            calibrated(&f, 0.95, None, 2).expect("calibrated");
        let sample = sample_rows(
            f.vectors.len(),
            outcome.samples as usize,
            f.seed,
        );
        let (nprobe, pool) =
            (outcome.nprobe as usize, outcome.pool as usize);
        let hits: Vec<u8> = sample
            .iter()
            .map(|&s| {
                naive_hits(
                    &f,
                    &f.vectors[s as usize],
                    Some(s),
                    nprobe,
                    pool,
                ) as u8
            })
            .collect();
        let stats = Stats::of_hits(&hits);
        assert!(
            outcome.reached
                && stats.lower_bound() >= 0.95 + CALIB_OFFSET,
            "{metric:?}: {outcome:?}, bound {}",
            stats.lower_bound()
        );
        assert_eq!(stats.mean(), outcome.recall);
    }
}

// ---- calibrating on the user's own queries ----

/// As a build calibrates on the user's `queries`.
fn calibrated_on(
    f: &Fixture,
    queries: &[Vec<f32>],
    target: f64,
    pinned_pool: Option<u32>,
    workers: usize,
) -> Option<Outcome> {
    let vectors: Vec<&[f32]> =
        queries.iter().map(Vec::as_slice).collect();
    let queries = external_queries(&vectors);

    Some(run(f, &queries, target, pinned_pool, workers, &|| {}))
}

/// Hits of `queries` at a pair, none of them left out: what a
/// fresh query set would read.
fn fresh_recall(
    f: &Fixture,
    queries: &[Vec<f32>],
    nprobe: u32,
    pool: u32,
) -> f64 {
    let hits: usize = queries
        .iter()
        .map(|q| {
            naive_hits(f, q, None, nprobe as usize, pool as usize)
        })
        .sum();

    hits as f64 / (TOP_K * queries.len()) as f64
}

#[test]
fn external_queries_have_the_exact_top_ten_of_the_whole_table_as_truth()
 {
    let mut rng = tk::Rng::new(11);

    for (rows, dims, values) in
        [(700usize, 5usize, 3usize), (600, 12, 40)]
    {
        let vectors: Vec<Vec<f32>> = (0..rows)
            .map(|_| {
                (0..dims).map(|_| rng.below(values) as f32).collect()
            })
            .collect();
        let refs: Vec<&[f32]> =
            vectors.iter().map(Vec::as_slice).collect();
        let mut queries: Vec<Vec<f32>> = (0..40)
            .map(|_| {
                (0..dims)
                    .map(|_| rng.below(values) as f32 + 0.5)
                    .collect()
            })
            .collect();
        queries.extend(vectors[..10].iter().cloned());
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let want: Vec<Vec<u32>> = queries
                .iter()
                .map(|q| {
                    brute_neighbours(&vectors, metric, q, None, &[])
                })
                .collect();
            let vector_refs: Vec<&[f32]> =
                queries.iter().map(Vec::as_slice).collect();
            let external = external_queries(&vector_refs);
            assert!(external.iter().all(|q| q.leave_out.is_none()));
            for workers in [0, 1, 4] {
                let got = exact_neighbours(
                    &refs, metric, &external, workers,
                );
                assert_eq!(
                    got, want,
                    "{metric:?}, {rows} rows, {workers} workers"
                );
            }
            if metric == Metric::L2 {
                for (row, truth) in want[40..].iter().enumerate() {
                    assert!(
                        truth.contains(&(row as u32)),
                        "a query equal to row {row} finds it: \
                         {truth:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn calibrating_on_queries_is_what_a_naive_scan_of_those_queries_gets()
{
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let f = mixture_fixture(32, 1500, 40, metric);
        // Fresh draws plus copies of table rows: a row-copy is
        // its own nearest neighbour here.
        let mut queries: Vec<Vec<f32>> = f.queries.clone();
        queries.extend(f.vectors[..20].iter().cloned());
        let outcome = calibrated_on(&f, &queries, 0.95, None, 3)
            .expect("calibrated");
        assert_eq!(outcome.samples as usize, queries.len());
        let hits: usize = queries
            .iter()
            .map(|q| {
                naive_hits(
                    &f,
                    q,
                    None,
                    outcome.nprobe as usize,
                    outcome.pool as usize,
                )
            })
            .sum();
        assert_eq!(
            outcome.recall,
            hits as f64 / (TOP_K * queries.len()) as f64,
            "{metric:?}: {outcome:?}"
        );
    }
}

#[test]
fn calibrating_on_queries_gives_one_outcome_for_any_worker_count() {
    let f = mixture_fixture(32, 1200, 30, Metric::L2);
    let first = calibrated_on(&f, &f.queries, 0.95, None, 0)
        .expect("calibrated");

    for workers in [1, 2, 5, 16] {
        assert_eq!(
            calibrated_on(&f, &f.queries, 0.95, None, workers),
            Some(first),
            "{workers} workers"
        );
    }
}

#[test]
fn the_query_sample_is_up_to_200_within_the_exact_pass_budget_and_never_below_50()
 {
    for (rows, want) in [
        (0, 200),
        (500, 200),
        (10_000, 200),
        (1_000_000, 200),
        (1_000_001, 199),
        (2_000_000, 100),
        (4_000_000, 50),
        (4_000_001, 50),
        (50_000_000, 50),
    ] {
        assert_eq!(query_sample_size(rows), want, "{rows} rows");
    }
    assert!(
        (500..5_000_000).step_by(997).all(|rows| query_sample_size(
            rows
        ) >= sample_size(
            rows
        ))
    );
    assert_eq!(
        [500, 10_000, 1_000_000].map(sample_size),
        [50, 200, 200],
        "the row sample's size is unchanged"
    );
}

/// Queries that are not like the rows (here every query is a
/// fresh draw moved by one fixed offset, the way a question
/// embedding sits apart from the passages it retrieves) are what
/// the table rows cannot stand in for: the rows read 0.98 and
/// fresh shifted queries 0.89.
#[test]
fn queries_unlike_the_rows_make_calibration_probe_more_lists_and_reach_the_target()
 {
    let (dim, rows, lists) = (32, 4_000, 100);
    let mut sp = spec(dim, 20);
    sp.noise_norm = 1.0;
    let data = tk::mixture(&sp, rows, 600, 1);
    let offset: Vec<f32> = tk::Rng::new(0x5416)
        .unit(dim)
        .iter()
        .map(|v| (v * 3.0) as f32)
        .collect();
    let shifted: Vec<Vec<f32>> = data
        .queries
        .iter()
        .map(|q| q.iter().zip(&offset).map(|(a, b)| a + b).collect())
        .collect();
    let (calibration, held_out) = shifted.split_at(200);
    let f = fixture_of(data.vectors, Vec::new(), lists, Metric::L2);

    let from_rows =
        calibrated(&f, 0.95, None, 3).expect("calibrated on rows");
    let from_queries = calibrated_on(&f, calibration, 0.95, None, 3)
        .expect("calibrated");
    let fresh_rows =
        fresh_recall(&f, held_out, from_rows.nprobe, from_rows.pool);
    let fresh_queries = fresh_recall(
        &f,
        held_out,
        from_queries.nprobe,
        from_queries.pool,
    );

    assert!(
        from_rows.reached && from_rows.recall >= 0.95 + CALIB_OFFSET
    );
    assert!(
        fresh_rows < 0.93,
        "premise: the row sample's pair {from_rows:?} reads \
         {fresh_rows:.3} on shifted queries"
    );
    assert!(
        from_queries.nprobe > from_rows.nprobe,
        "rows {from_rows:?}, queries {from_queries:?}"
    );
    assert!(
        from_queries.reached
            && from_queries.recall >= 0.95 + CALIB_OFFSET
    );
    // 0.964 here; the bound leaves room for another CPU's kernels
    // ranking a tie differently.
    assert!(
        fresh_queries >= 0.945 && fresh_queries > fresh_rows + 0.04,
        "{from_queries:?} reads {fresh_queries:.3} on held-out \
         shifted queries ({fresh_rows:.3} for rows)"
    );
}

/// The places scanned together fit the bytes given, at least one.
#[test]
fn places_at_once_fit_the_bytes() {
    let place = 200 * size_of::<Pair>() + 2_000 * 4;
    assert_eq!(places_at_once(200, 2_000, 10 * place), 10);
    assert_eq!(places_at_once(200, 2_000, 10 * place - 1), 9);
    assert_eq!(places_at_once(200, 2_000, 1), 1);
    assert_eq!(places_at_once(0, 0, 7), 7);
}

/// The sample's queries take the lists in the order a scan does,
/// the nearest groups' first, empty lists left out.
#[test]
fn calibration_ranks_the_lists_as_a_scan() {
    use crate::engine::cache::Ranking;

    for metric in [Metric::L2, Metric::Ip] {
        let mut f = mixture_fixture(32, 1_200, 160, metric);
        let mut pages = MemPages::of(&f);
        pages.counts[3] = 0;
        f.grouping = Grouping::cut(&f.centroids, vec![2; 80], metric);
        let mut directory = Directory::private(
            Shape {
                dim: 32,
                padded: 64,
                lists: 160,
                groups: 80,
            },
            0,
        )
        .unwrap();
        for (lists, center) in
            f.grouping.lists().zip(&f.grouping.centers)
        {
            directory.push_center(center.iter().copied());
            directory.open_group();
            for l in lists {
                let head = if pages.counts[l] > 0 {
                    1
                } else {
                    INVALID_BLOCK
                };
                directory.push(
                    f.centroids[l].iter().copied(),
                    head,
                    1,
                    |_, _| (),
                );
            }
        }
        let built = built_of(&f, &pages);
        let mut by_groups = 0;

        for query in &f.queries {
            let ranked = |ranking| -> Vec<u32> {
                directory
                    .ranked_first(ranking, metric, query, usize::MAX)
                    .into_iter()
                    .map(|(list, _)| list as u32)
                    .collect()
            };
            let scan = ranked(Ranking::ByGroups);
            assert_eq!(built.ranked(query), scan, "{metric:?}");
            by_groups += usize::from(scan != ranked(Ranking::Every));
        }
        assert!(
            by_groups > 0,
            "premise: the groups change the order"
        );
    }
}
