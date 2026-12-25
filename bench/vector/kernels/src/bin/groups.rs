//! The build's assign pass by groups of lists
//! (`pg_cubelet/src/engine/groups.rs` and the modules it uses,
//! included verbatim) against comparing every list. K-means trains
//! the lists as the build does, on `--per-list` rows a list in
//! batches of `--batch`; every row is assigned by both, and held-out
//! queries probe the lists in a scan's order.
//!
//! Reported per number of groups made (`--groups`; the engine's
//! where left out) and searched (`--searched`): the seconds to
//! assign every row and how many times faster than comparing every
//! list that is (run it on an idle machine); the share of rows in
//! another list than their nearest; and for each recall@10 of
//! `--targets`, the recall at the probe count that reaches it with
//! every list compared, and the rows a scan reads to reach it over
//! those it reads then. Recall is the lists' own, as `minibatch`
//! counts it.
//!
//! `cargo run --release --bin groups -- --base FILE --queries FILE
//! --dim D [--metric l2|cosine|ip] [--lists 10000]
//! [--per-list 100] [--batch 10] [--seed 1] [--rows N]
//! [--groups 100,200] [--searched 1,2,4,8,16,32]
//! [--query-count 1000] [--targets 0.9,0.95,0.99] [--threads 4]`
//! prints Markdown. The files are `minibatch`'s; `--rows` reads the
//! base's first `N` only.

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
// The build's own choices, `MIN_LISTS` and `SEARCHED`.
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

use groups::{Groups, default_groups};
use kmeans::{KMeans, MAX_ITERATIONS, TrainConfig, draw_sample};
use metric::Metric;
use recall::{Curve, TOP, assign, assign_by, list, read_rows, truth};
use std::time::Instant;

/// `f`'s result and the seconds it took.
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let out = f();

    (out, start.elapsed().as_secs_f64())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let number = |name: &str, default: usize| -> usize {
        value(name).map_or(default, |v| v.parse().expect("a number"))
    };
    let dim = number("--dim", 0);
    assert!(dim > 0, "--dim");
    let metric = match value("--metric").map_or("l2", |m| m.as_str())
    {
        "l2" => Metric::L2,
        "cosine" => Metric::Cosine,
        "ip" => Metric::Ip,
        other => panic!("--metric {other}"),
    };
    let n_lists = number("--lists", 10_000);
    let batch = number("--batch", 10);
    let per_list = number("--per-list", 100);
    let seed = number("--seed", 1) as u64;
    let threads = number("--threads", 4);
    let made: Vec<u32> =
        list(value("--groups"), &[default_groups(n_lists)]);
    let searched: Vec<usize> =
        list(value("--searched"), &[1, 2, 4, 8, 16, 32]);
    let targets: Vec<f64> =
        list(value("--targets"), &[0.9, 0.95, 0.99]);

    let data = read_rows(
        value("--base").expect("--base"),
        dim,
        number("--rows", usize::MAX),
    );
    let base: Vec<&[f32]> = data.chunks_exact(dim).collect();
    let query_data = read_rows(
        value("--queries").expect("--queries"),
        dim,
        number("--query-count", 1000),
    );
    let queries: Vec<&[f32]> = query_data.chunks_exact(dim).collect();
    let rows_n = base.len();
    assert!(rows_n >= TOP, "fewer than {TOP} rows");
    assert!(rows_n >= n_lists, "fewer rows than lists");
    let near = truth(&base, &queries, metric, threads);

    let count = (per_list * n_lists).min(rows_n);
    let (places, rng) = draw_sample(rows_n, count, seed);
    let sample: Vec<&[f32]> =
        places.iter().map(|&i| base[i]).collect();
    let mut batches = sample.chunks(batch * n_lists);
    let mut held: Vec<&[f32]> =
        batches.next().expect("a batch").to_vec();
    let km = KMeans::train_batches(
        &mut held,
        TrainConfig {
            dim,
            n_lists: n_lists as u32,
            metric,
            parallelism: threads,
            iterations: MAX_ITERATIONS,
            grouped_from: groups::MIN_LISTS,
        },
        rng,
        || {},
        |held| batches.next().map(|b| *held = b.to_vec()).is_some(),
    );

    let curve = |assigned: &[u32]| {
        let mut sizes = vec![0u32; km.centroids.len()];
        for &l in assigned {
            sizes[l as usize] += 1;
        }

        Curve::of(
            &km, &sizes, assigned, &queries, &near, metric, threads,
        )
    };
    let (every, every_s) =
        timed(|| assign(&km, &base, metric, threads));
    let full = curve(&every);
    let reach: Vec<(f64, f64)> =
        targets.iter().map(|&t| full.reach(t)).collect();

    println!(
        "## Rows assigned by groups: {rows_n} x {dim}-d, \
         {metric:?}, {n_lists} lists, {} queries, seed {seed}, \
         {threads} threads\n",
        queries.len()
    );
    println!(
        "Every list compared: {every_s:.2} s. `recall`: at the \
         probe count that reaches the target then; `+%`: the rows \
         read to reach it, over those read then.\n"
    );
    print!("| groups | searched | assign s | faster | other list |");
    for (t, (lists, rows)) in targets.iter().zip(&reach) {
        print!(
            " recall, {t} ({lists:.0} lists, {rows:.0} rows) | +% |"
        );
    }
    print!("\n|---|---|---|---|---|");
    for _ in &targets {
        print!("---|---|");
    }
    println!();
    for &n_groups in &made {
        let groups = Groups::new(
            &km.centroids,
            n_groups,
            metric,
            seed,
            threads,
        );
        for &searched in &searched {
            let (assigned, s) = timed(|| {
                assign_by(&base, threads, |chunk, out| {
                    groups.assign_rows(chunk, searched, out)
                })
            });
            let other = assigned
                .iter()
                .zip(&every)
                .filter(|(a, b)| a != b)
                .count();
            print!(
                "| {} | {searched} | {s:.2} | {:.1}x | {:.2}% |",
                groups.len(),
                every_s / s,
                100.0 * other as f64 / rows_n as f64
            );
            let grouped = curve(&assigned);
            for (&t, &(lists, rows)) in targets.iter().zip(&reach) {
                print!(
                    " {:.4} | {:+.1} |",
                    grouped.at(lists),
                    (grouped.reach(t).1 / rows - 1.0) * 100.0
                );
            }
            println!();
        }
    }
}
