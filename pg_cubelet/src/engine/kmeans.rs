//! Sample-based k-means for the IVF partitioning, with Faiss's
//! defaults for Jégou et al.'s IVF: at most 100,000 training points,
//! `n_lists = ceil(sqrt(N))` (lists of about `sqrt(N)` rows,
//! balancing list scans against lists probed) and a fixed 10 Lloyd
//! iterations. Centroids start as a random subset of the sample. For
//! cosine, centroids are renormalized after every update (spherical
//! k-means, Dhillon & Modha 2001): plain means shrink towards the
//! origin as points spread angularly.

#![forbid(unsafe_code)]

use std::thread;

use super::{
    metric::{Metric, exact_distance},
    rng::SplitMix64,
};

pub(crate) const MAX_SAMPLE_SIZE: usize = 100_000;
pub(crate) const MAX_ITERATIONS: usize = 10;

/// Chunk size of the update phase's reduction, fixed independently of
/// `parallelism`. Float addition is not associative, so the chunk
/// grid and the combine order decide the last bits; with both fixed,
/// `parallelism` only changes which thread sums which chunk, and
/// every worker count trains the same centroids
/// (`options::build_parallelism`; `tests/build_parallelism.rs`). 2048
/// makes dispatch negligible and still gives ~48 chunks at
/// `MAX_SAMPLE_SIZE`.
const UPDATE_CHUNK_SIZE: usize = 2048;

/// The rows k-means trains on, in the order drawn, read one at a
/// time from any worker: a sample held in another form (a
/// `halfvec`'s halves, at half the bytes) converts each row into the
/// reading worker's buffer, once a pass, not once a centroid.
pub(crate) trait Sample: Sync {
    fn len(&self) -> usize;

    /// Row `i`: borrowed, or converted into `buf`, which holds one.
    fn row<'a>(
        &'a self,
        i: usize,
        buf: &'a mut [f32],
    ) -> &'a [f32];
}

impl Sample for [&[f32]] {
    fn len(&self) -> usize {
        <[&[f32]]>::len(self)
    }

    fn row<'a>(
        &'a self,
        i: usize,
        _: &'a mut [f32],
    ) -> &'a [f32] {
        self[i]
    }
}

/// `ceil(sqrt(n))`, at least 1.
pub(crate) fn default_n_lists(n: usize) -> u32 {
    ((n as f64).sqrt().ceil() as u32).max(1)
}

pub(crate) struct KMeans {
    pub(crate) centroids: Vec<Vec<f32>>,
}

/// `n_lists` clamped to the sample size, not to `vectors.len()`:
/// initialization takes `n_lists` distinct points of the sample. A
/// free function so the clamp is tested at sizes k-means is too slow
/// for.
fn clamp_n_lists(
    requested: u32,
    sample_size: usize,
) -> usize {
    (requested as usize).clamp(1, sample_size)
}

impl KMeans {
    /// Trains `n_lists` centroids (clamped, [`clamp_n_lists`]) over
    /// at most [`MAX_SAMPLE_SIZE`] of `vectors`.
    #[cfg(test)]
    pub(crate) fn train<V: AsRef<[f32]> + Sync>(
        vectors: &[V],
        dim: usize,
        n_lists: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
    ) -> Self {
        let (sample_idx, rng) = draw_sample(vectors.len(), seed);
        let sample: Vec<&[f32]> =
            sample_idx.iter().map(|&i| vectors[i].as_ref()).collect();
        Self::train_sample(
            sample.as_slice(),
            dim,
            n_lists,
            metric,
            rng,
            parallelism,
        )
    }

    /// [`train`](Self::train) on the rows [`draw_sample`] chose, in
    /// its order, continuing its `rng`: the same centroids, without
    /// every row at hand.
    ///
    /// `parallelism` (0: serial; N: up to N scoped threads) never
    /// changes the result for a fixed input ([`UPDATE_CHUNK_SIZE`]).
    /// Worker closures never call into Postgres: only the caller's
    /// thread may (`build.rs`).
    pub(crate) fn train_sample<S: Sample + ?Sized>(
        sample: &S,
        dim: usize,
        n_lists: u32,
        metric: Metric,
        mut rng: SplitMix64,
        parallelism: usize,
    ) -> Self {
        assert!(
            sample.len() > 0,
            "pg_cubelet: k-means needs at least one vector"
        );
        let vectors = sample;
        let sample_size = sample.len();
        let mut buf = vec![0f32; dim];
        let identity: Vec<usize> = (0..sample_size).collect();
        let sample_idx = identity.as_slice();

        let n_lists = clamp_n_lists(n_lists, sample_size);

        // Random-subset initialization.
        let mut centroids: Vec<Vec<f32>> = sample_idx[..n_lists]
            .iter()
            .map(|&i| vectors.row(i, &mut buf).to_vec())
            .collect();
        if metric == Metric::Cosine {
            for c in &mut centroids {
                normalize_in_place(c);
            }
        }

        let mut assignment = vec![0usize; sample_size];
        for _ in 0..MAX_ITERATIONS {
            assign_step(
                &mut assignment,
                sample_idx,
                vectors,
                &centroids,
                metric.partition(),
                dim,
                parallelism,
            );

            // The order-sensitive reduction ([`update_step`]).
            let (sums, counts) = update_step(
                &assignment,
                sample_idx,
                vectors,
                n_lists,
                dim,
                parallelism,
            );
            for (c, (sum, &count)) in
                centroids.iter_mut().zip(sums.iter().zip(&counts))
            {
                if count == 0 {
                    // An empty cluster restarts at a random sample
                    // point instead of staying a dead centroid.
                    // Serial, from the one RNG stream and the merged
                    // counts, so it is deterministic too.
                    let idx = sample_idx[rng
                        .next_bounded(sample_size as u32)
                        as usize];
                    c.copy_from_slice(vectors.row(idx, &mut buf));
                } else {
                    for (ci, &s) in c.iter_mut().zip(sum) {
                        *ci = s / count as f32;
                    }
                }
                if metric == Metric::Cosine {
                    normalize_in_place(c);
                }
            }
        }

        KMeans { centroids }
    }

    /// The index of `vectors`'s nearest centroid, by `metric`'s
    /// [`Metric::partition`].
    pub(crate) fn assign(
        &self,
        vector: &[f32],
        metric: Metric,
    ) -> usize {
        nearest_centroid(vector, &self.centroids, metric.partition())
    }
}

fn nearest_centroid(
    v: &[f32],
    centroids: &[Vec<f32>],
    metric: Metric,
) -> usize {
    centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, exact_distance(metric, v, c)))
        // `total_cmp`: a large finite vector can overflow to NaN (Inf
        // - Inf), which must neither win nor panic the build; NaN
        // sorts last.
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .expect("pg_cubelet: k-means centroids must be non-empty")
        .0
}

fn normalize_in_place(v: &mut [f32]) {
    let norm = super::metric::l2_norm(v);
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// The rows k-means trains on (at most [`MAX_SAMPLE_SIZE`] of
/// `rows`, without replacement by a partial Fisher-Yates over row
/// numbers), and the generator [`KMeans::train_sample`] goes on with.
pub(crate) fn draw_sample(
    rows: usize,
    seed: u64,
) -> (Vec<usize>, SplitMix64) {
    let sample_size = rows.min(MAX_SAMPLE_SIZE);
    let mut indices: Vec<usize> = (0..rows).collect();
    // `for_domain`: the seed is shared with the rotation, which must
    // not draw the same sequence (`rng::domain`).
    let mut rng =
        SplitMix64::for_domain(seed, super::rng::domain::KMEANS);
    partial_shuffle(&mut indices, sample_size, &mut rng);
    indices.truncate(sample_size);
    (indices, rng)
}

/// Shuffles only enough of `indices` (partial Fisher–Yates) that the
/// first `k` are a uniform random `k`-subset: `k` is far smaller than
/// the table.
fn partial_shuffle(
    indices: &mut [usize],
    k: usize,
    rng: &mut SplitMix64,
) {
    let n = indices.len();
    let k = k.min(n);
    for i in 0..k {
        let j = i + rng.next_bounded((n - i) as u32) as usize;
        indices.swap(i, j);
    }
}

/// The assign phase: each `assignment[i]` depends on one vector and
/// the shared centroids, so any split across threads gives the serial
/// result. `parallelism <= 1` runs the same loop without threads.
fn assign_step<S: Sample + ?Sized>(
    assignment: &mut [usize],
    sample_idx: &[usize],
    vectors: &S,
    centroids: &[Vec<f32>],
    metric: Metric,
    dim: usize,
    parallelism: usize,
) {
    if parallelism <= 1 {
        let mut buf = vec![0f32; dim];
        for (slot, &vi) in assignment.iter_mut().zip(sample_idx) {
            *slot = nearest_centroid(
                vectors.row(vi, &mut buf),
                centroids,
                metric,
            );
        }
        return;
    }
    let workers = parallelism.min(assignment.len()).max(1);
    let chunk_len = assignment.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        for (a_chunk, i_chunk) in assignment
            .chunks_mut(chunk_len)
            .zip(sample_idx.chunks(chunk_len))
        {
            let centroids = &centroids;
            scope.spawn(move || {
                let mut buf = vec![0f32; dim];
                for (slot, &vi) in a_chunk.iter_mut().zip(i_chunk) {
                    *slot = nearest_centroid(
                        vectors.row(vi, &mut buf),
                        centroids,
                        metric,
                    );
                }
            });
        }
    });
}

/// One fixed-size chunk's partial sums and counts ([`update_step`]).
struct ChunkAccum {
    sums: Vec<Vec<f32>>,
    counts: Vec<u32>,
}

fn accumulate_chunk<S: Sample + ?Sized>(
    assignment_chunk: &[usize],
    sample_idx_chunk: &[usize],
    vectors: &S,
    n_lists: usize,
    dim: usize,
) -> ChunkAccum {
    let mut sums = vec![vec![0f32; dim]; n_lists];
    let mut counts = vec![0u32; n_lists];
    let mut buf = vec![0f32; dim];
    for (&cluster, &vi) in
        assignment_chunk.iter().zip(sample_idx_chunk)
    {
        counts[cluster] += 1;
        for (s, x) in
            sums[cluster].iter_mut().zip(vectors.row(vi, &mut buf))
        {
            *s += x;
        }
    }
    ChunkAccum { sums, counts }
}

/// The update phase: per-cluster sums and counts. Chunks of
/// [`UPDATE_CHUNK_SIZE`] are summed in isolation
/// ([`accumulate_chunk`]) and combined in ascending chunk order
/// whatever thread computed them, so every `parallelism` gives the
/// same bits.
fn update_step<S: Sample + ?Sized>(
    assignment: &[usize],
    sample_idx: &[usize],
    vectors: &S,
    n_lists: usize,
    dim: usize,
    parallelism: usize,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    let a_chunks: Vec<&[usize]> =
        assignment.chunks(UPDATE_CHUNK_SIZE).collect();
    let i_chunks: Vec<&[usize]> =
        sample_idx.chunks(UPDATE_CHUNK_SIZE).collect();
    let num_chunks = a_chunks.len();

    let chunk_accums: Vec<ChunkAccum> = if parallelism <= 1
        || num_chunks <= 1
    {
        a_chunks
            .iter()
            .zip(&i_chunks)
            .map(|(&ac, &ic)| {
                accumulate_chunk(ac, ic, vectors, n_lists, dim)
            })
            .collect()
    } else {
        let workers = parallelism.min(num_chunks);
        let group_size = num_chunks.div_ceil(workers);
        thread::scope(|scope| {
            let handles: Vec<_> = (0..num_chunks)
                .step_by(group_size)
                .map(|start| {
                    let end = (start + group_size).min(num_chunks);
                    let a_chunks = &a_chunks;
                    let i_chunks = &i_chunks;
                    scope.spawn(move || {
                        (start..end)
                            .map(|idx| {
                                accumulate_chunk(
                                    a_chunks[idx],
                                    i_chunks[idx],
                                    vectors,
                                    n_lists,
                                    dim,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            // Ascending group order: the fixed combine order.
            handles
                .into_iter()
                .flat_map(|h| {
                    h.join().expect(
                        "pg_cubelet: k-means update worker thread \
                         panicked",
                    )
                })
                .collect()
        })
    };

    let mut sums = vec![vec![0f32; dim]; n_lists];
    let mut counts = vec![0u32; n_lists];
    for chunk in &chunk_accums {
        for c in 0..n_lists {
            counts[c] += chunk.counts[c];
            for (s, x) in sums[c].iter_mut().zip(&chunk.sums[c]) {
                *s += x;
            }
        }
    }
    (sums, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_clustered_data(seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);
        let centers = [
            [0.0f32, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
            [100.0, 100.0],
        ];
        let mut data = vec![];
        for center in centers {
            for _ in 0..50 {
                let jitter =
                    |r: &mut SplitMix64| r.next_f32() * 4.0 - 2.0;
                data.push(vec![
                    center[0] + jitter(&mut rng),
                    center[1] + jitter(&mut rng),
                ]);
            }
        }
        data
    }

    #[test]
    fn default_n_lists_matches_ceil_sqrt() {
        assert_eq!(default_n_lists(100), 10);
        assert_eq!(default_n_lists(10_000), 100);
        assert_eq!(default_n_lists(0), 1);
        assert_eq!(default_n_lists(2), 2); // ceil(sqrt(2)) = 2
    }

    #[test]
    fn recovers_well_separated_clusters() {
        let data = make_clustered_data(1);
        let km = KMeans::train(&data, 2, 4, Metric::L2, 7, 0);
        assert_eq!(km.centroids.len(), 4);

        // Each trained centroid lands near exactly one of the four
        // true centres, and all four are covered.
        let true_centers = [
            [0.0f32, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
            [100.0, 100.0],
        ];
        let mut covered = vec![false; 4];
        for c in &km.centroids {
            let (closest, dist) = true_centers
                .iter()
                .enumerate()
                .map(|(i, t)| (i, exact_distance(Metric::L2, c, t)))
                .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap();
            assert!(
                dist < 5.0,
                "centroid {c:?} not near any true center \
                 (dist={dist})"
            );
            covered[closest] = true;
        }
        assert!(
            covered.iter().all(|&c| c),
            "not all clusters were recovered: {covered:?}"
        );
    }

    #[test]
    fn every_vector_gets_assigned_to_some_cluster() {
        let data = make_clustered_data(2);
        let km = KMeans::train(&data, 2, 4, Metric::L2, 3, 0);
        for v in &data {
            let c = km.assign(v, Metric::L2);
            assert!(c < 4);
        }
    }

    #[test]
    fn inner_product_partitions_offset_data_evenly() {
        let data: Vec<Vec<f32>> = make_clustered_data(4)
            .into_iter()
            .map(|v| v.iter().map(|x| x + 1000.0).collect())
            .collect();
        let km = KMeans::train(&data, 2, 4, Metric::Ip, 11, 0);
        let mut counts = [0usize; 4];
        for v in &data {
            counts[km.assign(v, Metric::Ip)] += 1;
        }
        assert_eq!(counts, [50; 4], "one list per blob");
    }

    #[test]
    fn cosine_centroids_are_unit_norm() {
        let data = make_clustered_data(5);
        let km = KMeans::train(&data, 2, 4, Metric::Cosine, 9, 0);
        for c in &km.centroids {
            let n = super::super::metric::l2_norm(c);
            assert!((n - 1.0).abs() < 1e-4, "centroid norm = {n}");
        }
    }

    #[test]
    fn n_lists_clamped_to_vector_count() {
        let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let km = KMeans::train(&data, 2, 100, Metric::L2, 1, 0);
        assert_eq!(km.centroids.len(), 2);
    }

    /// `vectors.len() > MAX_SAMPLE_SIZE` with `n_lists` in between:
    /// the clamp, tested directly ([`clamp_n_lists`]).
    #[test]
    fn clamp_n_lists_bounds_to_sample_size_not_vector_count() {
        assert_eq!(
            clamp_n_lists(500_000, MAX_SAMPLE_SIZE),
            MAX_SAMPLE_SIZE
        );
        assert_eq!(clamp_n_lists(50, MAX_SAMPLE_SIZE), 50);
        assert_eq!(clamp_n_lists(0, MAX_SAMPLE_SIZE), 1);
    }

    #[test]
    fn deterministic_given_same_seed() {
        let data = make_clustered_data(11);
        let km1 = KMeans::train(&data, 2, 4, Metric::L2, 42, 0);
        let km2 = KMeans::train(&data, 2, 4, Metric::L2, 42, 0);
        assert_eq!(km1.centroids, km2.centroids);
    }

    /// Past [`UPDATE_CHUNK_SIZE`], so `update_step` combines several
    /// chunks; for the determinism tests below.
    fn make_larger_clustered_data(seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);
        let n_clusters = 16;
        let centers: Vec<[f32; 3]> = (0..n_clusters)
            .map(|_| {
                [
                    rng.next_f32() * 200.0 - 100.0,
                    rng.next_f32() * 200.0 - 100.0,
                    rng.next_f32() * 200.0 - 100.0,
                ]
            })
            .collect();
        (0..6_000)
            .map(|i| {
                let c = &centers[i % n_clusters];
                vec![
                    c[0] + rng.next_f32() * 2.0 - 1.0,
                    c[1] + rng.next_f32() * 2.0 - 1.0,
                    c[2] + rng.next_f32() * 2.0 - 1.0,
                ]
            })
            .collect()
    }

    /// `parallelism` never changes the centroids, including counts
    /// that do not divide the chunks (3) or exceed them (64).
    /// `tests/build_parallelism.rs` checks the same through a build.
    #[test]
    fn parallelism_never_changes_trained_centroids() {
        let data = make_larger_clustered_data(2024);
        let serial = KMeans::train(&data, 3, 12, Metric::L2, 777, 0);
        for parallelism in [1, 2, 3, 4, 8, 64] {
            let parallel = KMeans::train(
                &data,
                3,
                12,
                Metric::L2,
                777,
                parallelism,
            );
            assert_eq!(
                serial.centroids, parallel.centroids,
                "parallelism={parallelism} diverged from the serial \
                 (0) result"
            );
        }
    }

    /// The same for cosine's renormalization after the combine.
    #[test]
    fn parallelism_never_changes_trained_centroids_cosine() {
        let data = make_larger_clustered_data(2025);
        let serial =
            KMeans::train(&data, 3, 9, Metric::Cosine, 555, 0);
        let parallel =
            KMeans::train(&data, 3, 9, Metric::Cosine, 555, 4);
        assert_eq!(serial.centroids, parallel.centroids);
    }

    /// The reduction itself: `parallelism` 0 and 4 give identical
    /// sums.
    #[test]
    fn update_step_reduction_is_parallelism_invariant() {
        let data = make_larger_clustered_data(99);
        let n_lists = 5;
        // A fixed, unconverged assignment: only the reduction
        // matters.
        let mut rng = SplitMix64::new(3);
        let assignment: Vec<usize> = (0..data.len())
            .map(|_| rng.next_bounded(n_lists as u32) as usize)
            .collect();
        let sample_idx: Vec<usize> = (0..data.len()).collect();
        let data: Vec<&[f32]> =
            data.iter().map(Vec::as_slice).collect();
        let data = data.as_slice();

        let (serial_sums, serial_counts) = update_step(
            &assignment,
            &sample_idx,
            data,
            n_lists,
            3,
            0,
        );
        for parallelism in [1, 2, 3, 4, 7] {
            let (sums, counts) = update_step(
                &assignment,
                &sample_idx,
                data,
                n_lists,
                3,
                parallelism,
            );
            assert_eq!(
                counts, serial_counts,
                "parallelism={parallelism}"
            );
            assert_eq!(
                sums, serial_sums,
                "parallelism={parallelism}"
            );
        }
    }
}
