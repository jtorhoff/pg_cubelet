//! k-means training and nearest-centroid assignment as pg_cubelet's
//! build runs them (`pg_cubelet/src/engine/kmeans.rs` and the
//! modules it uses, included verbatim): seconds per phase on a
//! synthetic Gaussian mixture, and the training objective (mean
//! squared distance to the assigned centroid) so a faster path is
//! seen to cluster as well. `cargo run --release --bin kmeans --
//! [--rows 100000] [--dim 768] [--lists 317,1000] [--threads 1,4]
//! [--quick]` prints Markdown.
//!
//! `train`: `KMeans::train_sample` over every row (a batch of the
//! build's sample is at most 100,000). `assign`: each row's nearest
//! centroid, as the build's assign pass finds it below
//! `groups::MIN_LISTS` lists, on `threads` threads.

// At the root, as `super::` in them expects their siblings.
#[path = "../../../../../pg_cubelet/src/engine/bounds.rs"]
mod bounds;
// `distance.rs` allows its own dead code outside tests.
#[path = "../../../../../pg_cubelet/src/engine/distance.rs"]
mod distance;
// Only the doctor reads its `name`s, `ALL` and `assumed`.
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/features.rs"]
mod features;
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/groups.rs"]
mod groups;
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/kmeans.rs"]
mod kmeans;
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/metric.rs"]
mod metric;
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/rng.rs"]
mod rng;

use kmeans::{KMeans, MAX_ITERATIONS, TrainConfig, draw_sample};
use metric::{Metric, exact_distance};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);

        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as u32) as f32 / (1u32 << 23) as f32
            - 1.0
    }

    /// Roughly normal (sum of four uniforms), unit variance.
    fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit())
            * 0.866
    }
}

/// `rows` points around `centers` Gaussian centres, `dim` a row:
/// clustered enough that k-means has structure to find.
fn mixture(
    rows: usize,
    dim: usize,
    centers: usize,
) -> Vec<f32> {
    let mut rng = Rng(0xC0FFEE);
    let middles: Vec<f32> =
        (0..centers * dim).map(|_| rng.normal()).collect();
    let mut out = Vec::with_capacity(rows * dim);
    for _ in 0..rows {
        let c = (rng.next() % centers as u64) as usize;
        let middle = &middles[c * dim..][..dim];
        out.extend(middle.iter().map(|&m| m + 0.5 * rng.normal()));
    }

    out
}

/// Each row's nearest centroid, on `threads` threads: by the
/// engine's blocked search (`assign_rows`), or for `exact` by
/// `assign`'s exact distances, one row at a time.
fn assign_all(
    km: &KMeans,
    rows: &[&[f32]],
    metric: Metric,
    threads: usize,
    exact: bool,
) -> Vec<usize> {
    let mut out = vec![0usize; rows.len()];
    let chunk = rows.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (o, r) in out.chunks_mut(chunk).zip(rows.chunks(chunk)) {
            scope.spawn(move || {
                if exact {
                    for (slot, row) in o.iter_mut().zip(r) {
                        *slot = km.assign(row, metric);
                    }
                } else {
                    km.assign_rows(r, metric, o);
                }
            });
        }
    });

    out
}

/// Mean squared L2 distance of each row to its assigned centroid.
fn objective(
    km: &KMeans,
    rows: &[&[f32]],
    assigned: &[usize],
) -> f64 {
    let total: f64 = rows
        .iter()
        .zip(assigned)
        .map(|(r, &c)| {
            let d = exact_distance(Metric::L2, r, &km.centroids[c]);
            f64::from(d) * f64::from(d)
        })
        .sum();

    total / rows.len() as f64
}

/// Median seconds of `trials` runs of `f`, and its last result.
fn time<T>(
    trials: usize,
    mut f: impl FnMut() -> T,
) -> (f64, T) {
    let mut samples = Vec::new();
    let mut last = None;
    for _ in 0..trials {
        let start = Instant::now();
        let out = black_box(f());
        samples.push(start.elapsed().as_secs_f64());
        last = Some(out);
    }
    samples.sort_by(f64::total_cmp);

    (samples[trials / 2], last.expect("at least one trial"))
}

fn list<T>(
    value: Option<&String>,
    default: &[T],
) -> Vec<T>
where
    T: std::str::FromStr + Clone,
{
    value.map_or_else(
        || default.to_vec(),
        |v| {
            v.split(',')
                .map(|x| x.parse().ok().expect("a number list"))
                .collect()
        },
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let quick = flag("--quick");
    let trials = if quick {
        1
    } else {
        3
    };
    let rows_n: usize = value("--rows")
        .map_or(100_000, |v| v.parse().expect("--rows"));
    let dim: usize =
        value("--dim").map_or(768, |v| v.parse().expect("--dim"));
    let lists: Vec<u32> = list(value("--lists"), &[317, 1000]);
    let threads: Vec<usize> = list(value("--threads"), &[1, 4]);

    let data = mixture(rows_n, dim, 2_000);
    let rows: Vec<&[f32]> = data.chunks_exact(dim).collect();

    println!(
        "## k-means, {rows_n} x {dim}-d: seconds (median of \
         {trials})\n"
    );
    println!(
        "Distance kernel: {}. `train`: `KMeans::train_sample` on \
         every row; `assign`: every row's nearest centroid. \
         `objective`: mean squared L2 distance to the assigned \
         centroid (lower is better). `agree`: the share of rows \
         assigned the centroid exact distances pick (`assign`).\n",
        distance::Kernel::best().name()
    );
    println!(
        "| metric | lists | threads | train s | assign s | \
         objective | agree |"
    );
    println!("|---|---|---|---|---|---|---|");

    for metric in [Metric::L2, Metric::Cosine] {
        for &n_lists in &lists {
            for &t in &threads {
                let (train_s, km) = time(trials, || {
                    let (_, rng) = draw_sample(
                        rows_n,
                        kmeans::MAX_BATCH_ROWS,
                        42,
                    );
                    KMeans::train_sample(
                        rows.as_slice(),
                        TrainConfig {
                            dim,
                            n_lists,
                            metric,
                            parallelism: t,
                            iterations: MAX_ITERATIONS,
                            grouped_from: groups::MIN_LISTS,
                        },
                        rng,
                    )
                });
                let (assign_s, assigned) = time(trials, || {
                    assign_all(&km, &rows, metric, t, false)
                });
                let exact = assign_all(&km, &rows, metric, 4, true);
                let agree = assigned
                    .iter()
                    .zip(&exact)
                    .filter(|(a, b)| a == b)
                    .count() as f64
                    / rows.len() as f64;
                println!(
                    "| {metric:?} | {n_lists} | {t} | {train_s:.2} \
                     | {assign_s:.2} | {:.3} | {agree:.5} |",
                    objective(&km, &rows, &assigned)
                );
            }
        }
    }
}
