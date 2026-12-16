use super::*;
use crate::engine::{
    kmeans::KMeans,
    metric::{exact_distance, normalise_into},
    options::{Precision, fallback_nprobe},
    rabitq::{self, Code, EncodeScratch},
    rotation::Rotation,
    rows::{ChunkedRows, Converted, FP8Unit, FP16, Held},
    testkit::{self as tk, MixtureSpec},
};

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
        lists: vec![Vec::new(); km.centroids.len()],
        codes: Vec::new(),
        rnorm: Vec::new(),
        dot: Vec::new(),
        rc: Vec::new(),
        metric,
        seed,
    };
    let (mut scratch, mut unit) =
        (EncodeScratch::default(), Vec::new());
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    for (row, v) in vectors.iter().enumerate() {
        let cluster = km.assign(v, metric);
        f.lists[cluster].push(row as u32);
        let x: &[f32] = if metric == Metric::Cosine {
            normalise_into(v, &mut unit);
            &unit
        } else {
            v
        };
        rabitq::encode_into(
            &rotation,
            x,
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

fn calibrated(
    f: &Fixture,
    target: f64,
    pinned_pool: Option<u32>,
    workers: usize,
) -> Option<Outcome> {
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: f.vectors[0].len(),
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    calibrate(
        &built,
        &refs,
        &Settings {
            target,
            pinned_pool,
            workers,
        },
        &|| {},
        None,
    )
    .ok()
}

fn brute_neighbours(
    vectors: &[Vec<f32>],
    metric: Metric,
    query: &[f32],
    skip: Option<u32>,
) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = vectors
        .iter()
        .enumerate()
        .filter(|(j, _)| Some(*j as u32) != skip)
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
    let rotation = Rotation::new(f.seed, query.len());
    let mut unit = Vec::new();
    let q: &[f32] = if f.metric == Metric::Cosine {
        normalise_into(query, &mut unit);
        &unit
    } else {
        query
    };
    let ptq = rotation.apply(q);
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
        let ptc = rotation.apply(centroid);
        let prep = rabitq::prepare_query(
            f.metric,
            q,
            &ptq,
            centroid,
            &ptc,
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
    let truth = brute_neighbours(&f.vectors, f.metric, query, skip);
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
    let queries =
        sample_queries(&refs, &sample_rows(refs.len(), 40, 5));
    for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
        let want =
            exact_neighbours_of(&refs, metric, &queries, 1, &|| {});
        for workers in [0, 1, 3] {
            let mut pass = ExactPass::new(metric, &queries, workers);
            let mut at = 0;
            let sizes = [1, 7, 0, 300, 2]
                .into_iter()
                .chain(std::iter::repeat(97));
            for size in sizes {
                let end = (at + size).min(refs.len());
                pass.feed(&refs[at..end]);
                at = end;
                if at == refs.len() {
                    break;
                }
            }
            assert_eq!(
                pass.finish(),
                want,
                "{metric:?}, {workers} workers"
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
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let want: Vec<Vec<u32>> = sample
                .iter()
                .map(|&s| {
                    brute_neighbours(
                        &vectors,
                        metric,
                        &vectors[s as usize],
                        Some(s),
                    )
                })
                .collect();
            for workers in [0, 1, 3, 8] {
                let got = exact_neighbours(
                    &refs,
                    metric,
                    &sample,
                    workers,
                    &|| {},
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

#[test]
fn a_resumed_scan_gets_the_hits_of_a_naive_scan_at_every_probe_count_and_pool()
 {
    let weak = MixtureSpec {
        noise_norm: 2.0,
        ..spec(32, 40)
    };
    let data = tk::mixture(&weak, 1_200, 0, 0x5CA7);
    let f = fixture_of(data.vectors, Vec::new(), 35, Metric::L2);
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: f.vectors[0].len(),
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
    let truth = exact_neighbours(&refs, f.metric, &sample, 2, &|| {});
    let engine = Engine::new(&built, &[]);
    let mut scans: Vec<QueryScan> = sample
        .iter()
        .zip(truth)
        .map(|(&row, t)| {
            QueryScan::new(&engine, sample_query(&refs, row), t)
        })
        .collect();
    let pools = [100u32, 200, 300];
    let mut imperfect = 0;
    for nprobe in [1usize, 3, 8, 20, 35] {
        for (scan, &row) in scans.iter_mut().zip(&sample) {
            let hits = scan.hits(&engine, nprobe, &pools, 300);
            for (&hit, &pool) in hits.iter().zip(&pools) {
                let query = &f.vectors[row as usize];
                let naive = naive_hits(
                    &f,
                    query,
                    Some(row),
                    nprobe,
                    pool as usize,
                );
                assert_eq!(
                    usize::from(hit),
                    naive,
                    "row {row}, {nprobe} lists, pool {pool}"
                );
                imperfect += usize::from(naive < TOP_K);
            }
        }
    }
    assert!(
        imperfect > 10,
        "premise: the settings differ in recall ({imperfect} \
         misses)"
    );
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
fn a_table_below_the_minimum_is_not_calibrated() {
    let few = mixture_fixture(16, MIN_ROWS - 1, 12, Metric::L2);
    assert_eq!(calibrated(&few, 0.95, None, 0), None);
    let enough = mixture_fixture(16, MIN_ROWS, 12, Metric::L2);
    assert!(calibrated(&enough, 0.95, None, 0).is_some());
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
            let (refs, built) = (refs_of(&f), built_of(&f));
            let engine = Engine::new(&built, &[]);
            let query = sample_query(&refs, 0);
            let scan = QueryScan::new(&engine, query, Vec::new());
            assert_eq!(scan.ranked.last(), Some(&3), "{metric:?}");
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
    for round in 0..20 {
        // Any order of arrival gives the same answer.
        for i in (1..offers.len()).rev() {
            offers.swap(i, rng.below(i + 1));
        }
        nearest = Nearest::default();
        offers.iter().for_each(|&(d, row)| nearest.offer(d, row));
        let rows: Vec<u32> =
            nearest.kept.iter().map(|e| e.1).collect();
        let want: Vec<u32> =
            std::iter::once(40).chain(0..=30).collect();
        assert_eq!(rows, want, "round {round}");
        assert!(
            nearest.kept.iter().all(|e| !e.0.is_nan()),
            "round {round}"
        );
    }
    // The tenth is the 8.0 of row 8: the infinity below it and
    // rows 0..=8 are the neighbours.
    assert_eq!(nearest.neighbours(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 40]);

    // With fewer numbers than the cap the NaNs follow them, a
    // negative one before a positive.
    let mut few = Nearest::default();
    for (d, row) in [
        (nan(false), 3),
        (1.0, 0),
        (nan(true), 2),
        (f32::INFINITY, 1),
    ] {
        few.offer(d, row);
    }
    assert_eq!(
        few.kept.iter().map(|e| e.1).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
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
        let want =
            exact_neighbours(&clean_refs, metric, &sample, 2, &|| {});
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
                    &refs,
                    metric,
                    &sample,
                    workers,
                    &|| {},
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
fn the_interrupt_hook_runs_between_phases() {
    let f = mixture_fixture(16, 800, 28, Metric::L2);
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: f.vectors[0].len(),
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    let calls = std::cell::Cell::new(0u32);
    let settings = Settings {
        target: 0.95,
        pinned_pool: None,
        workers: 2,
    };
    calibrate(
        &built,
        &refs,
        &settings,
        &|| calls.set(calls.get() + 1),
        None,
    )
    .expect("calibrated");
    assert!(calls.get() >= 2, "{} calls", calls.get());
}

fn exact_neighbours(
    vectors: &[&[f32]],
    metric: Metric,
    sample: &[u32],
    workers: usize,
    interrupt: &dyn Fn(),
) -> Vec<Vec<u32>> {
    let queries = sample_queries(vectors, sample);
    exact_neighbours_of(
        &vectors.to_vec(),
        metric,
        &queries,
        workers,
        interrupt,
    )
}

fn sample_query<'a>(
    refs: &[&'a [f32]],
    row: u32,
) -> Query<'a> {
    Query {
        vector: refs[row as usize],
        leave_out: Some(row),
    }
}

fn refs_of(f: &Fixture) -> Vec<&[f32]> {
    f.vectors.iter().map(Vec::as_slice).collect()
}

fn built_of(f: &Fixture) -> Built<'_> {
    Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: f.vectors[0].len(),
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    }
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
        let built = built_of(&f);
        let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
        let truth =
            exact_neighbours(&refs, metric, &sample, 2, &|| {});
        let engine = Engine::new(&built, &[]);
        for (&row, truth) in sample.iter().zip(truth) {
            assert!(
                !truth.contains(&row),
                "{metric:?}: row {row} in its own truth"
            );
            assert!(
                truth.len() >= TOP_K,
                "{metric:?}: row {row}: {truth:?}"
            );
            let mut scan = QueryScan::new(
                &engine,
                sample_query(&refs, row),
                truth,
            );
            scan.hits(&engine, f.centroids.len(), &[300], 2_000);
            assert_eq!(
                scan.best.len(),
                refs.len() - 1,
                "{metric:?}: every list probed, every other row \
                 a candidate"
            );
            assert!(
                scan.best.iter().all(|&(_, r)| r != row),
                "{metric:?}: row {row} is a candidate of its \
                 own search"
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
        let built = built_of(&f);
        let engine = Engine::new(&built, &[]);
        let sample = sample_rows(refs.len(), MIN_SAMPLES, f.seed);
        let truth =
            exact_neighbours(&refs, metric, &sample, 2, &|| {});
        // pools of 10 and 12 notice a row that stays among the
        // candidates: it takes a slot
        let pools = [10u32, 12, 100, 300];
        let probe_counts = [1usize, 3, 8, 20, 35];
        let mut imperfect = 0;
        for (&row, truth_in) in sample.iter().zip(truth) {
            let held_out = without_row(&f, row);
            let held_refs = refs_of(&held_out);
            let held_built = built_of(&held_out);
            let outside = Query {
                vector: &f.vectors[row as usize],
                leave_out: None,
            };
            let truth_out = exact_neighbours_of(
                &held_refs,
                metric,
                &[outside],
                2,
                &|| {},
            );
            let truth_out =
                truth_out.into_iter().next().expect("one query");
            let shifted: Vec<u32> = truth_in
                .iter()
                .map(|&r| {
                    if r > row {
                        r - 1
                    } else {
                        r
                    }
                })
                .collect();
            assert_eq!(
                shifted, truth_out,
                "{metric:?}: truth of row {row}"
            );

            let held_engine = Engine::new(&held_built, &[]);
            let mut left_out = QueryScan::new(
                &engine,
                sample_query(&refs, row),
                truth_in,
            );
            let mut outside =
                QueryScan::new(&held_engine, outside, truth_out);
            for nprobe in probe_counts {
                let a = left_out.hits(&engine, nprobe, &pools, 300);
                let b =
                    outside.hits(&held_engine, nprobe, &pools, 300);
                assert_eq!(
                    a, b,
                    "{metric:?}: row {row}, {nprobe} lists"
                );
                imperfect += a
                    .iter()
                    .filter(|&&h| usize::from(h) < TOP_K)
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

fn calibrated_on(
    f: &Fixture,
    queries: &[Vec<f32>],
    target: f64,
    pinned_pool: Option<u32>,
    workers: usize,
) -> Option<Outcome> {
    let refs = refs_of(f);
    let built = built_of(f);
    let queries: Vec<&[f32]> =
        queries.iter().map(Vec::as_slice).collect();
    calibrate_on(
        &built,
        &refs,
        &Settings {
            target,
            pinned_pool,
            workers,
        },
        &queries,
        &|| {},
        None,
    )
    .ok()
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
                .map(|q| brute_neighbours(&vectors, metric, q, None))
                .collect();
            let vector_refs: Vec<&[f32]> =
                queries.iter().map(Vec::as_slice).collect();
            let external = external_queries(&vector_refs);
            assert!(external.iter().all(|q| q.leave_out.is_none()));
            for workers in [0, 1, 4] {
                let got = exact_neighbours_of(
                    &refs,
                    metric,
                    &external,
                    workers,
                    &|| {},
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
fn a_table_below_the_minimum_or_no_queries_is_not_calibrated_on_queries()
 {
    let small = mixture_fixture(16, MIN_ROWS - 1, 8, Metric::L2);
    assert_eq!(
        calibrated_on(&small, &small.queries, 0.95, None, 2),
        None
    );
    let f = mixture_fixture(16, MIN_ROWS, 8, Metric::L2);
    assert_eq!(calibrated_on(&f, &[], 0.95, None, 2), None);
    assert!(calibrated_on(&f, &f.queries, 0.95, None, 2).is_some());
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

/// The table's rows for [`rescored_neighbours`], `gone` ones refused.
struct VecRows<'a> {
    rows: &'a [Vec<f32>],
    gone: &'a [u32],
    /// What [`ExactRows::reading_all`] was told.
    read_all: Option<ReadAll>,
}

impl ExactRows for VecRows<'_> {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn read(
        &mut self,
        row: u32,
        out: &mut Vec<f32>,
    ) -> bool {
        if self.gone.contains(&row) {
            return false;
        }
        out.clone_from(&self.rows[row as usize]);
        true
    }

    fn reading_all(
        &mut self,
        why: ReadAll,
    ) {
        assert_eq!(self.read_all.replace(why), None, "told once");
    }
}

/// The exact truth by brute force: rows but `skip`, within the
/// tenth distance (ties included), ascending by row.
fn exact_truth_of(
    rows: &[Vec<f32>],
    metric: Metric,
    query: &Query,
    skip: &[u32],
) -> Vec<u32> {
    let mut all = Nearest::default();
    for (r, v) in rows.iter().enumerate() {
        let r = r as u32;
        if query.leave_out != Some(r) && !skip.contains(&r) {
            all.offer(exact_distance(metric, query.vector, v), r);
        }
    }
    all.neighbours()
}

fn unit_rows(
    rng: &mut SplitMix64,
    n: usize,
    dim: usize,
) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| {
            let v: Vec<f32> = (0..dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .collect()
}

/// `exact` as a `vector` build at `precision` (a rounding one) holds
/// it, and the [`Rounding`] it observes. Not through `Spool`: its
/// Postgres calls do not link in a plain test on Linux.
fn held_copy(
    exact: &[Vec<f32>],
    precision: Precision,
) -> (Vec<Vec<f32>>, Rounding) {
    fn held_as<C: Converted>(
        exact: &[Vec<f32>]
    ) -> (Vec<Vec<f32>>, Rounding) {
        let mut rows = ChunkedRows::<C>::new(exact[0].len());
        let mut rounding = Rounding::default();
        let copy = exact
            .iter()
            .enumerate()
            .map(|(row, x)| {
                let mut back = Vec::new();
                rows.push(x);
                rows.read(row, &mut back);
                rounding.observe(x, &back);
                back
            })
            .collect();
        (copy, rounding)
    }
    match precision.held(false) {
        Held::FP16 => held_as::<FP16>(exact),
        Held::FP8Unit => held_as::<FP8Unit>(exact),
        Held::FP32 => panic!("{precision} does not round"),
    }
}

/// The distance to the nearest half (ties to even, a subnormal's
/// step below 2^-14) and to the nearest of 255 steps over [-1, 1].
#[test]
fn a_rounding_is_the_distance_to_the_nearest_value() {
    let half = |x: f64| {
        let e = x.abs().log2().floor().max(-14.0);
        let step = (e - 10.0).exp2();
        (x / step).round_ties_even() * step
    };
    let byte =
        |x: f64| ((x + 1.0) * 127.5).round_ties_even() / 127.5 - 1.0;
    let mut rng = SplitMix64::new(3);
    for _ in 0..200 {
        let x: Vec<f32> = (0..33)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .map(|x| x * x * x)
            .collect();
        let length = |f: &dyn Fn(f64) -> f64| {
            x.iter()
                .map(|&v| f(f64::from(v)).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let norm = length(&|v| v);
        for (precision, err) in [
            (Precision::F16, length(&|v| half(v) - v)),
            (Precision::F8Unit, length(&|v| byte(v) - v)),
        ] {
            let (_, got) =
                held_copy(std::slice::from_ref(&x), precision);
            // Rounded up, never below (a half decodes exactly).
            assert!(f64::from(got.norm) >= norm);
            if precision == Precision::F16 {
                assert!(f64::from(got.abs) >= err);
                assert!(f64::from(got.rel) >= err / norm);
            }
            for (got, want) in [
                (got.abs, err),
                (got.rel, err / norm),
                (got.norm, norm),
            ] {
                // The decode is in `f32`: its rounding, absolute,
                // over a norm above 1.
                assert!(
                    (f64::from(got) - want).abs()
                        <= 2e-6 * want + 1e-6,
                    "{precision}: {got} vs {want}"
                );
            }
        }
    }
}

/// [`rescored_neighbours`] against the brute force over the rows
/// but `gone`, each of `metrics`, 1 and 3 workers; the rows it found
/// gone are among `gone`, and it says it reads every row for
/// `read_all`.
fn assert_rescored(
    exact: &[Vec<f32>],
    precision: Precision,
    queries: &[Query],
    gone: &[u32],
    metrics: &[Metric],
    read_all: Option<ReadAll>,
) {
    let (copy, rounding) = held_copy(exact, precision);
    let refs: Vec<&[f32]> = copy.iter().map(Vec::as_slice).collect();
    for &metric in metrics {
        for workers in [1, 3] {
            let mut rows = VecRows {
                rows: exact,
                gone,
                read_all: None,
            };
            let got = rescored_neighbours(
                &refs,
                metric,
                queries,
                workers,
                &|| {},
                Exact {
                    rows: &mut rows,
                    rounding,
                },
            );
            for (q, got) in queries.iter().zip(&got.neighbours) {
                assert_eq!(
                    *got,
                    exact_truth_of(exact, metric, q, gone),
                    "{precision} {metric:?}, {workers} workers"
                );
            }
            assert!(got.gone.iter().all(|r| gone.contains(r)));
            assert_eq!(rows.read_all, read_all, "{metric:?}");
        }
    }
}

/// Ranked on the exact rows from candidates of a rounded copy, the
/// truth is the one an exact pass gives, for every metric, row and
/// outside queries (long ones too, for inner product), any worker
/// count, and rows gone from the table left out, a query's nearest
/// ones among them.
#[test]
fn rescored_truth_is_the_exact_truth() {
    let (n, dim) = (3_000, 48);
    let mut rng = SplitMix64::new(17);
    let exact = unit_rows(&mut rng, n, dim);
    let outside: Vec<Vec<f32>> = unit_rows(&mut rng, 5, dim)
        .into_iter()
        .zip([1.0, 10.0, 30.0, 60.0, 100.0])
        .map(|(v, s)| v.into_iter().map(|x| x * s).collect())
        .collect();
    let mut queries: Vec<Query> = (0..15u32)
        .map(|i| Query {
            vector: &exact[(i * 197) as usize],
            leave_out: Some(i * 197),
        })
        .collect();
    queries.extend(outside.iter().map(|v| Query {
        vector: v,
        leave_out: None,
    }));
    // Each query's three nearest gone, and a few others.
    let mut gone = vec![3u32, 600, 1_999];
    for q in &queries {
        let near = exact_truth_of(&exact, Metric::L2, q, &[]);
        let mut by: Vec<(f32, u32)> = near
            .iter()
            .map(|&r| {
                let d = exact_distance(
                    Metric::L2,
                    q.vector,
                    &exact[r as usize],
                );
                (d, r)
            })
            .collect();
        by.sort_by(|a, b| a.0.total_cmp(&b.0));
        gone.extend(by.iter().take(3).map(|&(_, r)| r));
    }
    gone.sort_unstable();
    gone.dedup();
    let all = [Metric::L2, Metric::Cosine, Metric::Ip];
    for precision in [Precision::F8Unit, Precision::F16] {
        assert_rescored(
            &exact, precision, &queries, &gone, &all, None,
        );
        assert_rescored(&exact, precision, &queries, &[], &all, None);
    }
    // The copy's own truth differs: the rescoring is what fixes it.
    let (copy, _) = held_copy(&exact, Precision::F8Unit);
    let refs: Vec<&[f32]> = copy.iter().map(Vec::as_slice).collect();
    let rounded = exact_neighbours_of(
        &refs,
        Metric::Cosine,
        &queries,
        1,
        &|| {},
    );
    let truths: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| exact_truth_of(&exact, Metric::Cosine, q, &[]))
        .collect();
    assert_ne!(rounded, truths, "f8unit rounds the neighbours");
}

/// Thousands of rows tied at a query's distance: kept past the
/// in-loop prune (4,096), the ties all ranked as the exact pass
/// ranks them.
#[test]
fn rescored_truth_keeps_ties_past_the_prune() {
    let mut rng = SplitMix64::new(5);
    let mut exact = unit_rows(&mut rng, 9_000, 16);
    for r in 1..5_000 {
        exact[r] = exact[0].clone();
    }
    let near: Vec<f32> = exact[0].iter().map(|x| x * 0.99).collect();
    let queries = [
        Query {
            vector: &near,
            leave_out: None,
        },
        Query {
            vector: &exact[7_000],
            leave_out: Some(7_000),
        },
    ];
    assert_rescored(
        &exact,
        Precision::F8Unit,
        &queries,
        &[2, 4_999],
        &[Metric::L2, Metric::Cosine],
        None,
    );
}

/// A row whose f16 copy is zero makes the cosine bound infinite:
/// every row is read instead, in rounds of 4,096, the same truth,
/// with rows gone in later rounds, a last round all gone, a query
/// whose row ends the second, and one whose row is gone.
#[test]
fn an_unbounded_rounding_reads_every_row() {
    let mut rng = SplitMix64::new(9);
    let mut exact = unit_rows(&mut rng, 9_000, 24);
    exact[10] = vec![1e-9; 24];
    let (_, rounding) = held_copy(&exact, Precision::F16);
    assert!(
        rounding_bound(Metric::Cosine, &exact[0], rounding)
            .is_infinite()
    );
    let queries: Vec<Query> = [0u32, 422, 4_500, 8_191]
        .iter()
        .map(|&row| Query {
            vector: &exact[row as usize],
            leave_out: Some(row),
        })
        .collect();
    let mut gone = vec![5, 422, 5_000, 6_000];
    gone.extend(8_192..9_000);
    assert_rescored(
        &exact,
        Precision::F16,
        &queries,
        &gone,
        &[Metric::Cosine],
        Some(ReadAll::Unbounded),
    );
}

/// Thousands of rows tied near many queries pass the candidates'
/// cap (65,536 here): every row is read instead, the same truth.
#[test]
fn crowded_candidates_read_every_row() {
    let mut rng = SplitMix64::new(31);
    let mut exact = unit_rows(&mut rng, 9_000, 16);
    for r in 1..5_000 {
        exact[r] = exact[0].clone();
    }
    let near: Vec<Vec<f32>> = (0..16)
        .map(|i| {
            let s = 0.99 - i as f32 * 0.001;
            exact[0].iter().map(|x| x * s).collect()
        })
        .collect();
    let queries: Vec<Query> = near
        .iter()
        .map(|v| Query {
            vector: v,
            leave_out: None,
        })
        .collect();
    assert_rescored(
        &exact,
        Precision::F8Unit,
        &queries,
        &[3, 7_000],
        &[Metric::L2],
        Some(ReadAll::Crowded {
            cap: 1 << 16,
            round: Round::First,
        }),
    );
}

/// Queries whose dozen nearest rows are all gone: the second round
/// cuts at infinity, keeps every row, passes the cap, and every row
/// is read instead, the same truth.
#[test]
fn a_crowded_second_round_reads_every_row() {
    let mut rng = SplitMix64::new(37);
    let mut exact = unit_rows(&mut rng, 9_000, 16);
    let centres = unit_rows(&mut rng, 8, 16);
    let mut gone = Vec::new();
    for (c, centre) in centres.iter().enumerate() {
        for j in 0..12 {
            let row = c * 12 + j;
            exact[row] = centre
                .iter()
                .map(|x| x + (j as f32 + 1.0) * 1e-4)
                .collect();
            gone.push(row as u32);
        }
    }
    let queries: Vec<Query> = centres
        .iter()
        .map(|v| Query {
            vector: v,
            leave_out: None,
        })
        .collect();
    assert_rescored(
        &exact,
        Precision::F8Unit,
        &queries,
        &gone,
        &[Metric::L2],
        Some(ReadAll::Crowded {
            cap: 1 << 16,
            round: Round::Second,
        }),
    );
}

/// The engine leaves out rows gone from the table: copies of live
/// rows, gone, would otherwise take half of a ten-row pool, their
/// codes their twins'.
#[test]
fn the_engine_leaves_out_gone_rows() {
    let data = tk::mixture(&spec(16, 20), 1_000, 0, 0x60E);
    let mut vectors = data.vectors;
    let copies: Vec<Vec<f32>> = vectors.clone();
    vectors.extend(copies);
    let f = fixture_of(vectors, Vec::new(), 20, Metric::L2);
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: 16,
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    let gone: Vec<u32> = (1_000..2_000).collect();
    let sample: Vec<u32> = (0..50).map(|i| i * 7).collect();
    let live: Vec<Vec<f32>> = f.vectors[..1_000].to_vec();
    let hits = |gone: &[u32]| -> usize {
        let engine = Engine::new(&built, gone);
        sample
            .iter()
            .map(|&row| {
                let query = sample_query(&refs, row);
                let truth =
                    exact_truth_of(&live, f.metric, &query, &[]);
                let mut scan = QueryScan::new(&engine, query, truth);
                usize::from(scan.hits(&engine, 20, &[10], 10)[0])
            })
            .sum()
    };
    let (left_out, kept) = (hits(&gone), hits(&[]));
    assert!(
        left_out >= TOP_K * sample.len() * 7 / 10
            && kept < left_out * 3 / 4,
        "{left_out} hits without the gone rows, {kept} with"
    );
}

/// A list with only gone rows takes no probe, as if it were empty.
#[test]
fn a_list_of_gone_rows_is_not_probed() {
    let f = mixture_fixture(16, 700, 20, Metric::L2);
    let (refs, built) = (refs_of(&f), built_of(&f));
    let list = (0..f.lists.len())
        .find(|&l| !f.lists[l].is_empty())
        .expect("a list with rows");
    let ranked = |gone: &[u32]| -> Vec<u32> {
        let engine = Engine::new(&built, gone);
        let query = sample_query(&refs, 0);
        QueryScan::new(&engine, query, Vec::new()).ranked
    };
    let mut expected = ranked(&[]);
    expected.retain(|&l| l as usize != list);
    assert_eq!(ranked(&f.lists[list]), expected);
    let all_but_one = &f.lists[list][1..];
    assert_eq!(ranked(all_but_one), ranked(&[]));
}

/// The candidate pass keeps the same rows fed in any batches, at
/// any worker count, and past its cap gives up rather than keep
/// fewer: every cap gives all the rows or none, the same at every
/// worker count.
#[test]
fn candidates_do_not_depend_on_the_batching() {
    let mut rng = SplitMix64::new(23);
    let exact = unit_rows(&mut rng, 2_500, 32);
    let (copy, rounding) = held_copy(&exact, Precision::F8Unit);
    let refs: Vec<&[f32]> = copy.iter().map(Vec::as_slice).collect();
    let queries: Vec<Query> = (0..8u32)
        .map(|i| Query {
            vector: &exact[(i * 301) as usize],
            leave_out: Some(i * 301),
        })
        .collect();
    let run = |chunk: usize, workers: usize, cap: usize| {
        let mut pass = CandidatePass::new(
            Metric::Cosine,
            &queries,
            rounding,
            None,
            32,
            workers,
            cap,
        );
        for batch in refs.chunks(chunk) {
            if pass.feed(batch).is_break() {
                break;
            }
        }
        pass.finish()
    };
    let whole =
        run(refs.len(), 1, usize::MAX).expect("under the cap");
    for workers in [1, 2] {
        for chunk in [refs.len(), 700, 1] {
            assert_eq!(
                run(chunk, workers, usize::MAX).as_ref(),
                Some(&whole)
            );
        }
    }
    let held: usize = whole.iter().map(|(_, rows)| rows.len()).sum();
    assert!(held > 8 * TOP_K);
    // Caps between the final count and the scan's peak included:
    // all rows or none, and the same at every worker count.
    for cap in [held / 2, held, held + 1, 2 * held, 4 * held, 30_000]
    {
        for chunk in [refs.len(), 700] {
            let one = run(chunk, 1, cap);
            assert!(
                one.as_ref().is_none_or(|got| *got == whole),
                "cap {cap}, {chunk} a batch"
            );
            for workers in [2, 3, 8] {
                assert_eq!(
                    run(chunk, workers, cap),
                    one,
                    "cap {cap}, {workers} workers, {chunk} a batch"
                );
            }
        }
    }
    assert_eq!(run(700, 1, held / 2), None);
}

/// Inner products of large rows that cancel, the answer in one small
/// component an f16 copy rounds: `f32` rounds the large partial sums
/// by far more than the copy strays (`|q| |x' - x|`), so only the
/// slack's `|q|` times the largest row norm keeps the exact top ten
/// among the candidates.
#[test]
fn inner_product_slack_covers_cancelling_rows() {
    let mut rng = SplitMix64::new(41);
    let dim = 16;
    // Seven of the fourteen large components up, seven down: they
    // cancel against a query that is 1,024 in each, exactly.
    let exact: Vec<Vec<f32>> = (0..3_000)
        .map(|_| {
            let mut signs = [1f32, -1.0].repeat(7);
            for i in (1..signs.len()).rev() {
                let j = rng.next_bounded(i as u32 + 1) as usize;
                signs.swap(i, j);
            }
            let mut v: Vec<f32> =
                signs.iter().map(|s| s * 1_024.0).collect();
            v.push(0.0);
            v.push(1e-3 + rng.next_f32() * 1e-3);
            v
        })
        .collect();
    let queries: Vec<Vec<f32>> = [1_024.0, -1_024.0, 512.0, 2_048.0]
        .iter()
        .map(|&last| {
            let mut q = vec![1_024f32; dim - 2];
            q.extend([0.0, last]);
            q
        })
        .collect();
    let queries: Vec<Query> = queries
        .iter()
        .map(|v| Query {
            vector: v,
            leave_out: None,
        })
        .collect();
    let (_, rounding) = held_copy(&exact, Precision::F16);
    assert!(
        rounding_bound(Metric::Ip, queries[0].vector, rounding)
            < 0.01,
        "premise: the copy strays little"
    );
    assert_rescored(
        &exact,
        Precision::F16,
        &queries,
        &[],
        &[Metric::Ip],
        None,
    );
}

/// With the low rows dead, the sample's replacements are drawn from
/// the rest uniformly, not from its start: the 1,200 newest rows,
/// nearly half the live ones, get their share of the sample.
#[test]
fn dead_sample_rows_are_replaced_uniformly() {
    let (rows, want) = (4_200, 84);
    let exact: Vec<Vec<f32>> =
        (0..rows).map(|i| vec![i as f32]).collect();
    let gone: Vec<u32> = (0..1_680).collect();
    let drawn = draw_live(
        rows,
        want,
        5,
        &mut VecRows {
            rows: &exact,
            gone: &gone,
            read_all: None,
        },
        &|| {},
    )
    .expect("live rows enough");
    assert_eq!(drawn.held.len(), want);
    assert!(drawn.gone.is_sorted());
    // 1,200 of the 2,520 live rows are past 3,000: about 40 of 84.
    let newest =
        drawn.held.iter().filter(|(r, _)| *r >= 3_000).count();
    assert!((25..=55).contains(&newest), "{newest} of {want}");
    // The same rows for the same seed.
    let again = draw_live(
        rows,
        want,
        5,
        &mut VecRows {
            rows: &exact,
            gone: &gone,
            read_all: None,
        },
        &|| {},
    )
    .expect("live rows enough");
    let rows_of = |d: &LiveSample| -> Vec<u32> {
        d.held.iter().map(|(r, _)| *r).collect()
    };
    assert_eq!(rows_of(&drawn), rows_of(&again));
}

/// With nearly every row dead the build tries 16 times the sample,
/// checking for a cancel every 256 rows, finds too few live ones,
/// and says how many of how many.
#[test]
fn a_mostly_dead_table_is_not_calibrated() {
    let f = mixture_fixture(16, 1_000, 10, Metric::L2);
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: 16,
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    // Every row but every 50th.
    let gone: Vec<u32> = (0..1_000).filter(|r| r % 50 != 0).collect();
    let interrupts = std::cell::Cell::new(0);
    let got = calibrate(
        &built,
        &refs,
        &Settings {
            target: 0.9,
            pinned_pool: None,
            workers: 1,
        },
        &|| interrupts.set(interrupts.get() + 1),
        Some(Exact {
            rows: &mut VecRows {
                rows: &f.vectors,
                gone: &gone,
                read_all: None,
            },
            rounding: Rounding::default(),
        }),
    );
    // A sample of 50, so 800 rows tried: about 16 of the 20 live.
    let tried = sample_size(1_000) * SAMPLE_REDRAWS;
    match got {
        Err(Skipped::Dead { live, tried: t }) => {
            assert_eq!(t, tried);
            assert!(live < MIN_SAMPLES && live > 0, "{live} live");
            assert_eq!(
                interrupts.get(),
                tried / SAMPLE_INTERRUPT_ROWS
            );
        }
        other => panic!("{:?}", other.map(|o| o.samples)),
    }
}

/// A sample short of live rows says how many it wanted; the user's
/// own queries are all it wants.
#[test]
fn a_short_sample_says_how_many_it_wanted() {
    let f = mixture_fixture(16, 5_000, 10, Metric::L2);
    let refs: Vec<&[f32]> =
        f.vectors.iter().map(Vec::as_slice).collect();
    let built = Built {
        metric: f.metric,
        seed: f.seed,
        kernel: Kernel::detect(),
        dim: 16,
        centroids: &f.centroids,
        lists: &f.lists,
        codes: &f.codes,
        rnorm: &f.rnorm,
        dot: &f.dot,
        rc: &f.rc,
    };
    let settings = Settings {
        target: 0.9,
        pinned_pool: None,
        workers: 1,
    };
    let queries = &refs[..7];
    let own =
        calibrate_on(&built, &refs, &settings, queries, &|| {}, None)
            .expect("calibrated");
    assert_eq!((own.samples, own.diagnostics.wanted), (7, 7));
    // A sample of 100, so 1,600 rows tried: about 80 live.
    let gone: Vec<u32> = (0..5_000).filter(|r| r % 20 != 0).collect();
    let drawn = calibrate(
        &built,
        &refs,
        &settings,
        &|| {},
        Some(Exact {
            rows: &mut VecRows {
                rows: &f.vectors,
                gone: &gone,
                read_all: None,
            },
            rounding: Rounding::default(),
        }),
    )
    .expect("live rows enough");
    assert_eq!(drawn.diagnostics.wanted as usize, sample_size(5_000));
    assert!(drawn.samples < drawn.diagnostics.wanted);
}
