//! What the k-means benches that measure recall share
//! (`bin/minibatch.rs`, `bin/groups.rs`): the vectors read, each
//! query's exact neighbours, and the rows a scan reads to a recall.
//! Included by each beside the engine's modules, at its root.

use crate::{
    kmeans::KMeans,
    metric::{Metric, exact_key},
};
use std::io::Read;

/// Neighbours counted a query.
pub(crate) const TOP: usize = 10;
/// Nearest rows kept a query: [`TOP`] and room for ties with the
/// last of them.
pub(crate) const KEPT: usize = 32;

/// The file's rows, `dim` `f32`s each, at most `limit` of them.
pub(crate) fn read_rows(
    path: &str,
    dim: usize,
    limit: usize,
) -> Vec<f32> {
    let mut file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"));
    let bytes = file.metadata().expect("metadata").len() as usize;
    assert!(
        bytes.is_multiple_of(4 * dim),
        "{path}: not {dim}-d rows"
    );
    let rows = (bytes / (4 * dim)).min(limit);
    let mut out = Vec::with_capacity(rows * dim);
    let mut buf = vec![0u8; 4 * dim * 4096];
    while out.len() < rows * dim {
        let want = (4 * (rows * dim - out.len())).min(buf.len());
        file.read_exact(&mut buf[..want]).expect("read");
        let (fours, _) = buf[..want].as_chunks::<4>();
        out.extend(fours.iter().map(|b| f32::from_le_bytes(*b)));
    }

    out
}

/// `f` over `items` in `threads` chunks, the results in order.
fn chunked<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&[T]) -> R + Sync,
) -> Vec<R> {
    let chunk = items.len().div_ceil(threads.max(1)).max(1);

    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| scope.spawn(|| f(c)))
            .collect();

        handles
            .into_iter()
            .map(|h| h.join().expect("worker"))
            .collect()
    })
}

/// Each query's exact neighbours: the rows no farther than its
/// tenth nearest.
pub(crate) fn truth(
    base: &[&[f32]],
    queries: &[&[f32]],
    metric: Metric,
    threads: usize,
) -> Vec<Vec<u32>> {
    chunked(queries, threads, |chunk| {
        chunk
            .iter()
            .map(|q| {
                let mut best: Vec<(f32, u32)> = Vec::new();
                for (i, row) in base.iter().enumerate() {
                    let key = exact_key(metric, q, row);
                    if best.len() == KEPT && key >= best[KEPT - 1].0 {
                        continue;
                    }
                    let at = best.partition_point(|b| b.0 <= key);
                    best.insert(at, (key, i as u32));
                    best.truncate(KEPT);
                }
                let tenth = best[TOP - 1].0;

                best.iter()
                    .filter(|b| b.0 <= tenth)
                    .map(|b| b.1)
                    .collect()
            })
            .collect::<Vec<Vec<u32>>>()
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Every row's list, as the build's assign pass finds it.
pub(crate) fn assign(
    km: &KMeans,
    base: &[&[f32]],
    metric: Metric,
    threads: usize,
) -> Vec<u32> {
    assign_by(base, threads, |chunk, out| {
        km.assign_rows(chunk, metric, out)
    })
}

/// Every row's list, as `assign_rows` finds it a chunk at a time.
pub(crate) fn assign_by(
    base: &[&[f32]],
    threads: usize,
    assign_rows: impl Fn(&[&[f32]], &mut [usize]) + Sync,
) -> Vec<u32> {
    chunked(base, threads, |chunk| {
        let mut out = vec![0usize; chunk.len()];
        assign_rows(chunk, &mut out);

        out
    })
    .into_iter()
    .flatten()
    .map(|c| c as u32)
    .collect()
}

/// Mean recall@10 and mean rows read after probing `p` lists, at
/// index `p` (`0..=lists`).
pub(crate) struct Curve {
    recall: Vec<f64>,
    rows: Vec<f64>,
}

impl Curve {
    pub(crate) fn of(
        km: &KMeans,
        sizes: &[u32],
        assigned: &[u32],
        queries: &[&[f32]],
        truth: &[Vec<u32>],
        metric: Metric,
        threads: usize,
    ) -> Self {
        let lists = sizes.len();
        let pairs: Vec<(&[f32], &Vec<u32>)> =
            queries.iter().copied().zip(truth).collect();
        let parts = chunked(&pairs, threads, |chunk| {
            let mut recall = vec![0f64; lists + 1];
            let mut rows = vec![0f64; lists + 1];
            let mut rank = vec![0usize; lists];
            for (q, near) in chunk {
                let mut order: Vec<(f32, usize)> = km
                    .centroids
                    .iter()
                    .enumerate()
                    .map(|(l, c)| (exact_key(metric, q, c), l))
                    .collect();
                order.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (p, &(_, l)) in order.iter().enumerate() {
                    rank[l] = p;
                }
                // Neighbours a list holds, by its place in the
                // probe order.
                let mut held = vec![0usize; lists];
                for &row in near.iter() {
                    held[rank[assigned[row as usize] as usize]] += 1;
                }
                let (mut found, mut read) = (0usize, 0u64);
                for (p, &(_, l)) in order.iter().enumerate() {
                    found += held[p];
                    read += u64::from(sizes[l]);
                    recall[p + 1] +=
                        found.min(TOP) as f64 / TOP as f64;
                    rows[p + 1] += read as f64;
                }
            }

            (recall, rows)
        });
        let mut recall = vec![0f64; lists + 1];
        let mut rows = vec![0f64; lists + 1];
        for (r, w) in parts {
            for p in 0..=lists {
                recall[p] += r[p] / queries.len() as f64;
                rows[p] += w[p] / queries.len() as f64;
            }
        }

        Curve { recall, rows }
    }

    /// Mean recall at `lists` probed, between two probe counts in
    /// proportion.
    #[allow(dead_code)] // `groups`
    pub(crate) fn at(
        &self,
        lists: f64,
    ) -> f64 {
        let last = self.recall.len() - 1;
        let below = (lists as usize).min(last);
        let above = (below + 1).min(last);

        self.recall[below]
            + lists.fract()
                * (self.recall[above] - self.recall[below])
    }

    /// The lists probed and the rows read where mean recall
    /// reaches `target`, between two probe counts in proportion.
    pub(crate) fn reach(
        &self,
        target: f64,
    ) -> (f64, f64) {
        let Some(p) = self.recall.iter().position(|&r| r >= target)
        else {
            return (f64::NAN, f64::NAN);
        };
        if p == 0 {
            return (0.0, 0.0);
        }
        let part = (target - self.recall[p - 1])
            / (self.recall[p] - self.recall[p - 1]);

        (
            (p - 1) as f64 + part,
            self.rows[p - 1]
                + part * (self.rows[p] - self.rows[p - 1]),
        )
    }
}

pub(crate) fn list<T>(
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
