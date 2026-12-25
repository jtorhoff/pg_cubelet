//! K-means on a sample of several batches. The engine's k-means
//! (`pg_cubelet/src/engine/kmeans.rs` and the modules it uses,
//! included verbatim) trains on `m` sample rows a list for each `m`
//! of `--per-list`, in batches of `--batch` rows a list, four ways:
//!
//! - `first`: Lloyd's iterations on the first batch, the rest
//!   unread: a sample capped at one batch.
//! - `batches`: the build's. Lloyd's iterations on the first batch,
//!   then a mini-batch step a further batch.
//! - `steps`: one Lloyd iteration on the first batch, then the
//!   steps: mini-batch k-means from the random start.
//! - `whole`: Lloyd's iterations on every sample row at once, which
//!   takes the memory and ten times the time.
//!
//! Every row then goes to its nearest list, and held-out
//! queries probe the lists in a scan's order (nearest centroid
//! first, by the index's metric).
//!
//! Reported per `m` and way: the rows a scan reads (the summed
//! sizes of the lists it probes) to reach each mean recall@10 of
//! `--targets`, interpolated between probe counts, against `whole`
//! at the largest `m`. Recall is the lists' own: the share of the
//! exact ten nearest (rows tied with the tenth count, as
//! calibration counts them) lying in the probed lists, which is
//! what a scan returns once its rescore pool is large enough.
//! `objective`: the mean squared L2 distance of a row to its
//! centroid, which the RaBitQ estimator's error grows with.
//! `uneven`: the size of the list an average row lies in, over the
//! even `rows / lists`.
//!
//! `cargo run --release --bin minibatch -- --base FILE --queries
//! FILE --dim D [--metric l2|cosine|ip] [--lists 1000]
//! [--batch 10] [--per-list 50,250] [--seeds 1,2,3]
//! [--ways first,batches,steps,whole] [--query-count 1000]
//! [--targets 0.9,0.95,0.99] [--threads 8]` prints Markdown. The
//! files are raw little-endian `f32`s, `dim` a row, e.g. from the
//! harness's cache: `python -c "import numpy as np; z =
//! np.load('sift1m.npz'); z['vectors'].tofile('base.f32');
//! z['queries'].tofile('queries.f32')"`.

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
#[path = "../recall.rs"]
mod recall;

use kmeans::{KMeans, MAX_ITERATIONS, TrainConfig, draw_sample};
use metric::Metric;
use recall::{Curve, KEPT, TOP, assign, list, read_rows, truth};
use std::time::Instant;

/// How a sample of several batches is trained on (the file's
/// header).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    First,
    Batches,
    Steps,
    Whole,
}

impl Way {
    fn named(name: &str) -> Way {
        match name {
            "first" => Way::First,
            "batches" => Way::Batches,
            "steps" => Way::Steps,
            "whole" => Way::Whole,
            other => panic!("--ways {other}"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Way::First => "first",
            Way::Batches => "batches",
            Way::Steps => "steps",
            Way::Whole => "whole",
        }
    }

    /// The centroids of `sample` in batches of `batch` rows.
    fn train(
        self,
        sample: &[&[f32]],
        batch: usize,
        n_lists: u32,
        metric: Metric,
        rng: rng::SplitMix64,
        threads: usize,
    ) -> KMeans {
        let dim = sample[0].len();
        let (rows, iterations) = match self {
            Way::First => {
                (&sample[..batch.min(sample.len())], MAX_ITERATIONS)
            }
            Way::Whole | Way::Batches => (sample, MAX_ITERATIONS),
            Way::Steps => (sample, 1),
        };
        let batch = match self {
            Way::First | Way::Whole => rows.len(),
            Way::Batches | Way::Steps => batch,
        };
        let mut batches = rows.chunks(batch.max(1));
        let mut held: Vec<&[f32]> =
            batches.next().expect("a batch").to_vec();

        KMeans::train_batches(
            &mut held,
            TrainConfig {
                dim,
                n_lists,
                metric,
                parallelism: threads,
                iterations,
                grouped_from: groups::MIN_LISTS,
            },
            rng,
            || {},
            |held| {
                batches.next().map(|b| *held = b.to_vec()).is_some()
            },
        )
    }
}

/// One trained and measured index.
struct Run {
    per_list: usize,
    way: Way,
    objective: f64,
    uneven: f64,
    train_s: f64,
    /// Lists probed and rows read, a target.
    reach: Vec<(f64, f64)>,
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for x in xs {
        sum += x;
        n += 1;
    }

    sum / n as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let dim: usize = value("--dim").expect("--dim").parse().unwrap();
    let metric = match value("--metric").map_or("l2", |m| m.as_str())
    {
        "l2" => Metric::L2,
        "cosine" => Metric::Cosine,
        "ip" => Metric::Ip,
        other => panic!("--metric {other}"),
    };
    let lists: Vec<u32> = list(value("--lists"), &[1000]);
    let batch: usize =
        value("--batch").map_or(10, |v| v.parse().unwrap());
    let per_list: Vec<usize> = list(value("--per-list"), &[50, 250]);
    let seeds: Vec<u64> = list(value("--seeds"), &[1, 2, 3]);
    let ways: Vec<Way> = value("--ways")
        .map_or("first,batches,steps,whole", |w| w.as_str())
        .split(',')
        .map(Way::named)
        .collect();
    let targets: Vec<f64> =
        list(value("--targets"), &[0.9, 0.95, 0.99]);
    let threads: usize =
        value("--threads").map_or(8, |v| v.parse().unwrap());
    let query_count: usize =
        value("--query-count").map_or(1000, |v| v.parse().unwrap());

    let base_path = value("--base").expect("--base");
    let data = read_rows(base_path, dim, usize::MAX);
    let base: Vec<&[f32]> = data.chunks_exact(dim).collect();
    let query_data = read_rows(
        value("--queries").expect("--queries"),
        dim,
        query_count,
    );
    let queries: Vec<&[f32]> = query_data.chunks_exact(dim).collect();
    assert!(base.len() >= TOP, "fewer than {TOP} rows");
    let near = truth(&base, &queries, metric, threads);
    let cut = near.iter().filter(|n| n.len() == KEPT).count();
    if cut > 0 {
        // Ties past the rows kept are left out of the truth.
        eprintln!(
            "{cut} queries have {KEPT} or more rows as near as \
             their tenth: their recall may be undercounted"
        );
    }
    let rows_n = base.len();

    println!(
        "## k-means in batches of {batch} rows a list: {rows_n} x \
         {dim}-d, {metric:?}, {} queries, seeds {seeds:?}\n",
        queries.len()
    );
    println!(
        "Mean of the seeds. `rows read`: the rows of the lists a \
         scan probes to reach the mean recall@10, and in brackets \
         the lists; `+%`: over `whole` at the largest sample, with \
         the seeds' least and most. The ways, `objective` and \
         `uneven` as in the file's header.\n"
    );

    for &n_lists in &lists {
        let mut runs: Vec<Run> = Vec::new();
        for &m in &per_list {
            let count = m * n_lists as usize;
            if count > rows_n {
                eprintln!(
                    "skipped {m} rows a list of {n_lists} lists: \
                     more than the {rows_n} rows"
                );
                continue;
            }
            for (&seed, &way) in seeds
                .iter()
                .flat_map(|s| ways.iter().map(move |w| (s, w)))
            {
                // One batch is the same whatever the sample.
                if way == Way::First && m != per_list[0] {
                    continue;
                }
                let (places, rng) = draw_sample(rows_n, count, seed);
                let sample: Vec<&[f32]> =
                    places.iter().map(|&i| base[i]).collect();
                let start = Instant::now();
                let km = way.train(
                    &sample,
                    batch * n_lists as usize,
                    n_lists,
                    metric,
                    rng,
                    threads,
                );
                let train_s = start.elapsed().as_secs_f64();
                let assigned = assign(&km, &base, metric, threads);
                let mut sizes = vec![0u32; km.centroids.len()];
                for &l in &assigned {
                    sizes[l as usize] += 1;
                }
                let objective = mean(base.iter().zip(&assigned).map(
                    |(row, &l)| {
                        f64::from(distance::l2_sq(
                            row,
                            &km.centroids[l as usize],
                        ))
                    },
                ));
                let even = rows_n as f64 / sizes.len() as f64;
                let uneven = sizes
                    .iter()
                    .map(|&s| f64::from(s) * f64::from(s))
                    .sum::<f64>()
                    / rows_n as f64
                    / even;
                let curve = Curve::of(
                    &km, &sizes, &assigned, &queries, &near, metric,
                    threads,
                );
                let reach: Vec<(f64, f64)> =
                    targets.iter().map(|&t| curve.reach(t)).collect();
                eprintln!(
                    "lists {n_lists} m {m} {} seed {seed}: train \
                     {train_s:.1} s, objective {objective:.5}, \
                     uneven {uneven:.3}, reach {reach:.1?}",
                    way.name()
                );
                runs.push(Run {
                    per_list: m,
                    way,
                    objective,
                    uneven,
                    train_s,
                    reach,
                });
            }
        }

        let of = |m: usize, way: Way| {
            runs.iter()
                .filter(move |r| r.per_list == m && r.way == way)
        };
        // Over `whole` at the largest sample, else the last way.
        let Some(top) = runs
            .iter()
            .map(|r| (r.way == Way::Whole, r.per_list))
            .max()
            .map(|(_, m)| m)
        else {
            continue;
        };
        let top_way = if ways.contains(&Way::Whole) {
            Way::Whole
        } else {
            *ways.last().expect("a way")
        };
        let base_objective =
            mean(of(top, top_way).map(|r| r.objective));
        let base_rows: Vec<f64> = (0..targets.len())
            .map(|t| mean(of(top, top_way).map(|r| r.reach[t].1)))
            .collect();

        println!("### {n_lists} lists\n");
        print!(
            "| rows a list | way | train s | objective | uneven |"
        );
        for t in &targets {
            print!(" rows read, {t} | +% |");
        }
        print!("\n|---|---|---|---|---|");
        for _ in &targets {
            print!("---|---|");
        }
        println!();
        for (&m, &way) in per_list
            .iter()
            .flat_map(|m| ways.iter().map(move |w| (m, w)))
        {
            if of(m, way).next().is_none() {
                continue;
            }
            let shown = if way == Way::First {
                batch
            } else {
                m
            };
            print!(
                "| {shown} | {} | {:.1} | {:+.1}% | {:.2} |",
                way.name(),
                mean(of(m, way).map(|r| r.train_s)),
                (mean(of(m, way).map(|r| r.objective))
                    / base_objective
                    - 1.0)
                    * 100.0,
                mean(of(m, way).map(|r| r.uneven)),
            );
            for (t, &base_row) in base_rows.iter().enumerate() {
                let over =
                    |rows: f64| (rows / base_row - 1.0) * 100.0;
                let each: Vec<f64> =
                    of(m, way).map(|r| over(r.reach[t].1)).collect();
                print!(
                    " {:.0} ({:.1}) | {:+.1} ({:+.1} to {:+.1}) |",
                    mean(of(m, way).map(|r| r.reach[t].1)),
                    mean(of(m, way).map(|r| r.reach[t].0)),
                    over(mean(of(m, way).map(|r| r.reach[t].1))),
                    each.iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min),
                    each.iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max),
                );
            }
            println!();
        }
        println!();
    }
}
