//! Sample-based k-means for the IVF partitioning, with Faiss's
//! defaults for Jégou et al.'s IVF: `n_lists = ceil(sqrt(N))` (lists
//! of about `sqrt(N)` rows, balancing list scans against lists
//! probed) and a fixed 10 Lloyd iterations over at most 100,000
//! training points. A larger sample ([`full_sample`]) comes in
//! batches of as many, held one at a time: the iterations run on
//! the first, and each further batch is one step of mini-batch
//! k-means (Sculley, "Web-Scale K-Means Clustering", WWW 2010).
//! An iteration skips the comparisons that cannot change it
//! ([`super::bounds`]); a step over many lists assigns by groups of
//! them ([`super::groups`]).
//! Centroids start as a random subset of the first batch. For
//! cosine, centroids are renormalized after every update (spherical
//! k-means, Dhillon & Modha 2001): plain means shrink towards the
//! origin as points spread angularly.
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use std::thread;

use super::{
    bounds::Bounds,
    distance::{self, BLOCK_ROWS},
    groups::{self, Groups},
    metric::{Metric, exact_distance, in_index_space},
    rng::SplitMix64,
};

/// Most rows of a batch of the sample: those Lloyd's iterations
/// run on, and those of a mini-batch step.
pub(crate) const MAX_BATCH_ROWS: usize = 100_000;
pub(crate) const MAX_ITERATIONS: usize = 10;

/// Chunk size of the update phase's sums, fixed independently of
/// `parallelism`. Float addition is not associative, so the chunk
/// grid and the combine order decide the last bits: a cluster adds
/// its rows' per-chunk sums in chunk order, whichever thread owns
/// the cluster, and every worker count trains the same centroids
/// (`options::build_parallelism`; `tests/build_parallelism.rs`). 2048
/// gives ~48 chunks at `MAX_BATCH_ROWS`.
const UPDATE_CHUNK_SIZE: usize = 2048;

/// The rows k-means trains on, in the order drawn, read one at a
/// time from any worker: a sample held in another form (a
/// `halfvec`'s FP16s, or E3M4 bytes times a row's scale, plus the
/// sample's center where the row is held less it) converts each
/// row into the reading worker's buffer, once a read, not once a
/// centroid.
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

/// A batch a caller replaces whole
/// ([`KMeans::train_batches`]).
impl Sample for Vec<&[f32]> {
    fn len(&self) -> usize {
        Vec::len(self)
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

/// How [`KMeans::train_batches`] trains, whatever the rows.
#[derive(Clone, Copy)]
pub(crate) struct TrainConfig {
    pub(crate) dim: usize,
    /// Clamped to the first batch ([`clamp_n_lists`]).
    pub(crate) n_lists: u32,
    pub(crate) metric: Metric,
    /// 0: serial; N: up to N scoped threads. Never changes the
    /// result for a fixed input ([`UPDATE_CHUNK_SIZE`]).
    pub(crate) parallelism: usize,
    /// Of Lloyd's on the first batch, at least one (the build's:
    /// [`MAX_ITERATIONS`]).
    pub(crate) iterations: usize,
    /// Fewest lists a mini-batch step assigns by groups (the
    /// build's: [`groups::MIN_LISTS`]).
    pub(crate) grouped_from: usize,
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
    /// the full sample of `vectors` ([`full_sample`]), in batches
    /// of at most [`MAX_BATCH_ROWS`].
    #[cfg(test)]
    pub(crate) fn train<V: AsRef<[f32]> + Sync>(
        vectors: &[V],
        dim: usize,
        n_lists: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
    ) -> Self {
        let (sample_idx, rng) = draw_sample(
            vectors.len(),
            full_sample(vectors.len(), n_lists),
            seed,
        );
        let mut batches =
            sample_idx.chunks(MAX_BATCH_ROWS).map(|b| {
                b.iter().map(|&i| vectors[i].as_ref()).collect()
            });
        let mut batch: Vec<&[f32]> =
            batches.next().unwrap_or_default();

        Self::train_batches(
            &mut batch,
            TrainConfig {
                dim,
                n_lists,
                metric,
                parallelism,
                iterations: MAX_ITERATIONS,
                grouped_from: groups::MIN_LISTS,
            },
            rng,
            || {},
            |batch| match batches.next() {
                Some(next) => {
                    *batch = next;
                    true
                }
                None => false,
            },
        )
    }

    /// [`train_batches`](Self::train_batches) on a sample of one
    /// batch.
    // tests and `bench/vector/kernels`
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn train_sample<S: Sample + ?Sized>(
        sample: &S,
        config: TrainConfig,
        rng: SplitMix64,
    ) -> Self {
        Self::train_until(sample, config, rng, true)
    }

    /// [`train_sample`](Self::train_sample), stopping at a fixed
    /// point only for `stop_early`: without, every iteration runs,
    /// which a test compares with.
    #[cfg_attr(not(test), allow(dead_code))]
    fn train_until<S: Sample + ?Sized>(
        sample: &S,
        config: TrainConfig,
        rng: SplitMix64,
        stop_early: bool,
    ) -> Self {
        let mut training = Training::start(sample, config, rng);
        training.iterate(sample, || {}, stop_early);

        training.finish()
    }

    /// [`train`](Self::train) on the rows [`draw_sample`] chose, in
    /// its order, continuing its `rng`: the same centroids, without
    /// every row at hand. `batch` holds the sample's first batch,
    /// and `next` puts the next in its place, `false` after the
    /// last. Lloyd's iterations run on the first batch, `tick` (a
    /// cancel check) before and, without threads, during each, and
    /// each further batch is one mini-batch step
    /// ([`Training::step`]), which takes `tick` too.
    ///
    /// Worker closures never call into Postgres: only the caller's
    /// thread may (`build/`), which `tick` and `next` run on.
    ///
    /// For centroids of a size the caller bounds: a build's, whose
    /// size `n_lists` sets, are
    /// [`try_train_batches`](Self::try_train_batches)'.
    pub(crate) fn train_batches<S: Sample + ?Sized>(
        batch: &mut S,
        config: TrainConfig,
        rng: SplitMix64,
        tick: impl FnMut(),
        next: impl FnMut(&mut S) -> bool,
    ) -> Self {
        Self::try_train_batches(batch, config, rng, tick, next)
            .expect("pg_cubelet: no memory for the centroids")
    }

    /// [`train_batches`](Self::train_batches), `None` where the
    /// memory for the centroids is not to be had
    /// ([`Training::try_start`]).
    pub(crate) fn try_train_batches<S: Sample + ?Sized>(
        batch: &mut S,
        config: TrainConfig,
        rng: SplitMix64,
        mut tick: impl FnMut(),
        mut next: impl FnMut(&mut S) -> bool,
    ) -> Option<Self> {
        let mut training = Training::try_start(&*batch, config, rng)?;
        training.iterate(&*batch, &mut tick, true);
        while next(batch) {
            training.step(&*batch, &mut tick);
        }

        Some(training.finish())
    }

    /// Each of `rows`' nearest centroid by `metric`'s
    /// [`Metric::partition`] into `out`: what
    /// [`assign`](Self::assign) picks, found blocked
    /// ([`Keyed::nearest_rows`]).
    pub(crate) fn assign_rows(
        &self,
        rows: &[&[f32]],
        metric: Metric,
        out: &mut [usize],
    ) {
        let centroids: Vec<&[f32]> =
            self.centroids.iter().map(Vec::as_slice).collect();
        Keyed::new(centroids, metric).nearest_rows(rows, out);
    }

    /// The index of `vectors`'s nearest centroid, by `metric`'s
    /// [`Metric::partition`], from exact distances, a row at a time:
    /// what [`assign_rows`](Self::assign_rows) is tested and
    /// benchmarked against.
    // tests and `bench/vector/kernels`
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn assign(
        &self,
        vector: &[f32],
        metric: Metric,
    ) -> usize {
        nearest_centroid(vector, &self.centroids, metric.partition())
    }
}

/// A centroid in training: the mean of the rows summed for it
/// (`sum / count`), renormalized for cosine.
#[derive(Clone)]
struct Cluster {
    centroid: Vec<f32>,
    sum: Vec<f32>,
    count: u32,
}

impl Cluster {
    /// At `centroid`, no row summed yet.
    #[cfg(test)]
    fn at(centroid: Vec<f32>) -> Cluster {
        Cluster {
            sum: vec![0.0; centroid.len()],
            count: 0,
            centroid,
        }
    }

    /// At `row`, no row summed yet; `None` where the memory is not
    /// to be had.
    fn try_at(
        metric: Metric,
        row: &[f32],
    ) -> Option<Cluster> {
        let mut centroid = try_zeros(row.len())?;
        centroid.copy_from_slice(row);

        Some(Cluster {
            sum: try_zeros(row.len())?,
            count: 0,
            centroid: in_index_space(metric, centroid),
        })
    }

    /// Forgets the rows summed; the centroid stays.
    fn clear(&mut self) {
        self.sum.fill(0.0);
        self.count = 0;
    }
}

#[cfg(test)]
thread_local! {
    /// TEST-ONLY: [`try_zeros`] refuses once it has given this many.
    static REFUSE_ZEROS_AFTER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// `n` zeros, `None` where the memory is not to be had: a failed
/// allocation aborts the process, with Postgres the whole server.
fn try_zeros(n: usize) -> Option<Vec<f32>> {
    #[cfg(test)]
    if let Some(left) = REFUSE_ZEROS_AFTER.get() {
        if left == 0 {
            return None;
        }
        REFUSE_ZEROS_AFTER.set(Some(left - 1));
    }
    let mut zeros = Vec::new();
    zeros.try_reserve_exact(n).ok()?;
    zeros.resize(n, 0.0);

    Some(zeros)
}

fn centroids(clusters: &[Cluster]) -> Vec<&[f32]> {
    clusters.iter().map(|c| c.centroid.as_slice()).collect()
}

/// K-means under way: [`iterate`](Self::iterate) on the first
/// batch, then a [`step`](Self::step) each further one.
struct Training {
    clusters: Vec<Cluster>,
    rng: SplitMix64,
    config: TrainConfig,
}

impl Training {
    /// `config.n_lists` centroids (clamped, [`clamp_n_lists`]) at
    /// the first rows of `sample`: a random subset, as it is
    /// shuffled. `None` where the memory for them is not to be had:
    /// `n_lists` sets their size ([`scratch_bytes`]), not the
    /// build's memory.
    fn try_start<S: Sample + ?Sized>(
        sample: &S,
        config: TrainConfig,
        rng: SplitMix64,
    ) -> Option<Training> {
        assert!(
            sample.len() > 0,
            "pg_cubelet: k-means needs at least one vector"
        );
        let n_lists = clamp_n_lists(config.n_lists, sample.len());
        let mut buf = vec![0f32; config.dim];
        let mut clusters = Vec::new();
        clusters.try_reserve_exact(n_lists).ok()?;
        for i in 0..n_lists {
            let row = sample.row(i, &mut buf);
            clusters.push(Cluster::try_at(config.metric, row)?);
        }

        Some(Training {
            clusters,
            rng,
            config,
        })
    }

    /// [`try_start`](Self::try_start) with the memory at hand.
    #[cfg_attr(not(test), allow(dead_code))]
    fn start<S: Sample + ?Sized>(
        sample: &S,
        config: TrainConfig,
        rng: SplitMix64,
    ) -> Training {
        Self::try_start(sample, config, rng)
            .expect("pg_cubelet: no memory for the centroids")
    }

    fn finish(self) -> KMeans {
        KMeans {
            centroids: self
                .clusters
                .into_iter()
                .map(|c| c.centroid)
                .collect(),
        }
    }

    /// Up to `config.iterations` of Lloyd's over `sample`, `tick`
    /// before and during each ([`Bounds::assign`]): each assigns its
    /// rows and leaves every centroid the mean of its own.
    /// `stop_early` stops at a fixed point.
    /// After the first, an iteration compares a row only with the
    /// centroids that can have become its nearest ([`Bounds`]): its
    /// assignment is what comparing every one gives.
    fn iterate<S: Sample + ?Sized>(
        &mut self,
        sample: &S,
        mut tick: impl FnMut(),
        stop_early: bool,
    ) {
        let TrainConfig {
            dim,
            metric,
            parallelism,
            iterations,
            ..
        } = self.config;
        // internal: every caller's count is a constant. Without an
        // iteration no cluster has a row, and the first step would
        // restart those its batch leaves empty.
        assert!(iterations > 0, "pg_cubelet: no k-means iteration");
        let sample_idx: Vec<usize> = (0..sample.len()).collect();
        let mut bounds = Bounds::new(
            metric,
            dim,
            sample.len(),
            self.clusters.len(),
        );
        // Whether the last update restarted an empty cluster: an
        // assignment equal to the one it was made of, with none
        // restarted, would update to the centroids it was made with,
        // and every later iteration repeat it. Stopping there gives
        // the centroids all `iterations` would. True before the first
        // update: there is nothing to repeat yet.
        let mut restarted = true;
        for _ in 0..iterations {
            let moved = bounds.assign(
                sample,
                &centroids(&self.clusters),
                parallelism,
                &mut tick,
            );
            if stop_early && !restarted && !moved {
                break;
            }
            // Each iteration's means are of its own assignment.
            self.clusters.iter_mut().for_each(Cluster::clear);
            let (assignment, mut moves) = bounds.lists_and_moves();
            restarted = self.update(
                assignment,
                &sample_idx,
                sample,
                |list, old, new| moves.moved(list, old, new),
            );
        }
    }

    /// One step of mini-batch k-means (Sculley 2010) over `batch`,
    /// rows the centroids have not seen: assigns them, and moves
    /// each centroid to the mean of every row assigned to it so
    /// far, these and the earlier batches'. That is the paper's
    /// update at its per-centre rate, one over those rows' number,
    /// summed a batch at a time.
    ///
    /// From `config.grouped_from` lists on, a row goes to the
    /// nearest list of its nearest groups ([`Groups`]), made anew
    /// of the centroids each step. `tick` runs as those are made,
    /// and before the rows are assigned.
    fn step<S: Sample + ?Sized>(
        &mut self,
        batch: &S,
        tick: &mut dyn FnMut(),
    ) {
        if batch.len() == 0 {
            return;
        }
        let batch_idx: Vec<usize> = (0..batch.len()).collect();
        let mut assignment = vec![0usize; batch.len()];
        self.assign(&mut assignment, &batch_idx, batch, tick);
        self.update(&assignment, &batch_idx, batch, |_, _, _| ());
    }

    fn assign<S: Sample + ?Sized>(
        &mut self,
        assignment: &mut [usize],
        sample_idx: &[usize],
        sample: &S,
        tick: &mut dyn FnMut(),
    ) {
        let TrainConfig {
            dim,
            metric,
            parallelism,
            grouped_from,
            ..
        } = self.config;
        let centroids = centroids(&self.clusters);
        let n_lists = centroids.len();
        if n_lists < grouped_from {
            let centroids = Keyed::new(centroids, metric);
            tick();
            assign_step(
                assignment,
                sample_idx,
                sample,
                dim,
                parallelism,
                BLOCK_ROWS,
                |rows, out| centroids.nearest_rows(rows, out),
            );

            return;
        }
        let groups = Groups::ticking(
            &centroids,
            groups::default_groups(n_lists),
            metric,
            self.rng.next_u64(),
            parallelism,
            tick,
        );
        tick();
        assign_step(
            assignment,
            sample_idx,
            sample,
            dim,
            parallelism,
            grouped_rows(parallelism),
            |rows, out| {
                groups.assign_rows(rows, groups::SEARCHED, out)
            },
        );
    }

    /// Adds `sample`'s rows to their clusters' sums and counts (the
    /// order-sensitive reduction, [`update_step`]), and leaves each
    /// centroid its mean. Each list's centroid before and after
    /// goes to `moved`. Whether a cluster restarted.
    fn update<S: Sample + ?Sized>(
        &mut self,
        assignment: &[usize],
        sample_idx: &[usize],
        sample: &S,
        mut moved: impl FnMut(usize, &[f32], &[f32]),
    ) -> bool {
        let TrainConfig {
            dim,
            metric,
            parallelism,
            ..
        } = self.config;
        update_step(
            assignment,
            sample_idx,
            sample,
            &mut self.clusters,
            dim,
            parallelism,
        );
        let mut restarted = false;
        let mut buf = vec![0f32; dim];
        let mut old = vec![0f32; dim];
        for (list, cluster) in self.clusters.iter_mut().enumerate() {
            let c = &mut cluster.centroid;
            old.copy_from_slice(c);
            if cluster.count == 0 {
                // An empty cluster restarts at a random sample
                // point instead of staying a dead centroid.
                // Serial, from the one RNG stream and the merged
                // counts, so it is deterministic too.
                restarted = true;
                let idx = self.rng.next_bounded(sample.len() as u32);
                c.copy_from_slice(sample.row(idx as usize, &mut buf));
            } else {
                for (ci, &s) in c.iter_mut().zip(&cluster.sum) {
                    *ci = s / cluster.count as f32;
                }
            }
            if metric == Metric::Cosine {
                distance::normalize(c);
            }
            moved(list, &old, c);
        }

        restarted
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn nearest_centroid(
    v: &[f32],
    centroids: &[Vec<f32>],
    metric: Metric,
) -> usize {
    centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, nan_as_inf(exact_distance(metric, v, c))))
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .expect("pg_cubelet: k-means centroids must be non-empty")
        .0
}

/// A large finite vector can overflow a distance to NaN (`inf -
/// inf`), which must neither win nor panic the build: as `+inf`, it
/// ranks last under `total_cmp` whatever its sign bit.
pub(super) fn nan_as_inf(d: f32) -> f32 {
    if d.is_nan() {
        f32::INFINITY
    } else {
        d
    }
}

/// The rows k-means trains on (`count` of `rows`, distinct, drawn
/// by [`SplitMix64::distinct`] in memory proportional to the
/// sample), and the generator [`KMeans::train_batches`] goes on
/// with. Shuffled: initialization takes the first `n_lists`, which
/// must be a uniform subset, not the lowest row numbers, and every
/// batch is any rows of the table, not a stretch of it.
pub(crate) fn draw_sample(
    rows: usize,
    count: usize,
    seed: u64,
) -> (Vec<usize>, SplitMix64) {
    // `for_domain`: the seed is shared with the rotation, which must
    // not draw the same sequence (`rng::domain`).
    let mut rng =
        SplitMix64::for_domain(seed, super::rng::domain::KMEANS);
    let mut sample: Vec<usize> = rng
        .distinct(rows, count)
        .into_iter()
        .map(|r| r as usize)
        .collect();
    rng.shuffle(&mut sample);

    (sample, rng)
}

/// Rows a list of a batch at least, whatever the memory: what a
/// full batch gives 100M rows (100,000 for 10,000 lists).
pub(crate) const MIN_ROWS_PER_LIST: usize = 10;

/// Sample rows a list where one batch leaves fewer, from 400 lists
/// on. Measured (`bench/vector/kernels`' `minibatch`: 1M rows in
/// 1,000 lists, recall@10 0.95, over Lloyd's on 1,000 rows a list
/// at once): after one batch of 10 rows a list, what 100M rows
/// leave, a scan read 44% more rows on SIFT1M and 39% on wiki_dpr
/// 768-d; after further batches to 250 a list 12% and 8%, to 1,000
/// a list 7% and 3%. The further rows cost a read each and one
/// Lloyd iteration together, and buy less as they grow: 250 is a
/// choice between the two.
pub(crate) const ROWS_PER_LIST: usize = 250;

/// The full sample of `live` rows in `n_lists` lists: a batch
/// ([`MAX_BATCH_ROWS`]) or [`ROWS_PER_LIST`] a list, whichever is
/// more, or every row. The lists are those the first batch trains
/// ([`batch_lists`]): at most a row of it each.
pub(crate) fn full_sample(
    live: usize,
    n_lists: u32,
) -> usize {
    let lists = batch_lists(live, n_lists);

    live.min(MAX_BATCH_ROWS.max(ROWS_PER_LIST.saturating_mul(lists)))
}

/// Bytes k-means holds besides its sample: the centroids and their
/// sums, and the rows a step assigns by groups at a time
/// ([`GROUPED_ROWS`]). Each worker's keys ([`Keyed::each_keys`]) and
/// few rows else, small beside them, are left out: the sample, so
/// the index, must not depend on `parallelism`.
pub(crate) fn scratch_bytes(
    n_lists: usize,
    dim: usize,
) -> u64 {
    let grouped = if n_lists < groups::MIN_LISTS {
        0
    } else {
        GROUPED_ROWS
    };

    ((n_lists * 2 + grouped) * dim * size_of::<f32>()) as u64
}

/// Bytes k-means holds per sample row: the row's `vector_bytes`,
/// and two indices, a bound ([`Bounds`]) and a member slot.
pub(crate) fn bytes_per_row(vector_bytes: usize) -> u64 {
    (vector_bytes
        + 2 * size_of::<usize>()
        + size_of::<f64>()
        + size_of::<u32>()) as u64
}

/// Bytes k-means holds for a batch of `rows` rows of the sample
/// of `live` rows, a row held in `vector_bytes`.
pub(crate) fn batch_bytes(
    live: usize,
    n_lists: u32,
    dim: usize,
    vector_bytes: usize,
    rows: usize,
) -> u64 {
    let lists = batch_lists(live, n_lists);

    scratch_bytes(lists, dim)
        + rows as u64 * bytes_per_row(vector_bytes)
}

/// The lists a batch of the sample of `live` rows trains.
pub(crate) fn batch_lists(
    live: usize,
    n_lists: u32,
) -> usize {
    clamp_n_lists(n_lists, live.clamp(1, MAX_BATCH_ROWS))
}

/// Rows of a batch of the sample of `live` rows within `memory`
/// bytes, a row held in `vector_bytes`: all up to
/// [`MAX_BATCH_ROWS`], fewer to fit, never fewer than
/// [`MIN_ROWS_PER_LIST`] a list.
pub(crate) fn batch_size(
    live: usize,
    n_lists: u32,
    dim: usize,
    vector_bytes: usize,
    memory: u64,
) -> usize {
    let full = live.min(MAX_BATCH_ROWS);
    let lists = batch_lists(live, n_lists);
    let free = memory.saturating_sub(scratch_bytes(lists, dim));
    let fits = usize::try_from(free / bytes_per_row(vector_bytes))
        .unwrap_or(usize::MAX);

    fits.max(MIN_ROWS_PER_LIST * lists).min(full)
}

/// Centroids with what a key ([`Self::each_keys`]) needs of them
/// besides themselves: each one's norm, and the term of its key by
/// `metric` (for L2 `|c|^2`, for cosine `1 / |c|`, 0 for a zero
/// centroid).
pub(super) struct Keyed<C> {
    centroids: Vec<C>,
    metric: Metric,
    norm: Vec<f32>,
    term: Vec<f32>,
}

impl<C: AsRef<[f32]>> Keyed<C> {
    /// `centroids`, compared by `metric`'s [`Metric::partition`].
    pub(super) fn new(
        centroids: Vec<C>,
        metric: Metric,
    ) -> Self {
        assert!(!centroids.is_empty(), "pg_cubelet: no centroids");
        let metric = metric.partition();
        let sq: Vec<f32> = centroids
            .iter()
            .map(|c| distance::dot(c.as_ref(), c.as_ref()))
            .collect();
        let norm: Vec<f32> = sq.iter().map(|s| s.sqrt()).collect();
        let term = match metric {
            Metric::Cosine => norm
                .iter()
                .map(|&n| {
                    if n > 0.0 && n.is_finite() {
                        1.0 / n
                    } else {
                        0.0
                    }
                })
                .collect(),
            _ => sq,
        };

        Keyed {
            centroids,
            metric,
            norm,
            term,
        }
    }

    #[cfg(test)]
    pub(super) fn centroids(&self) -> &[C] {
        &self.centroids
    }

    /// The exact distance of `row` to centroid `c`, NaN last.
    pub(super) fn exact(
        &self,
        row: &[f32],
        c: usize,
    ) -> f32 {
        nan_as_inf(exact_distance(
            self.metric,
            row,
            self.centroids[c].as_ref(),
        ))
    }

    /// Every row's keys of the first `k` centroids, in the rows'
    /// order, to `each` with the row's place, from
    /// [`distance::dot_rows`]' dot products: `|c|^2 - 2 x.c` for L2
    /// and `-x.c / |c|` for cosine, the distance's order for a fixed
    /// row (`|x|` terms dropped). A key's rounding grows with
    /// `|c|^2`, not with the distance (data far from the origin), so
    /// a key is only a filter: a caller ranks those within their
    /// error bounds ([`RowKeys::slack`]) by the exact distance. A
    /// row's keys do not depend on its neighbours.
    pub(super) fn each_keys(
        &self,
        rows: &[&[f32]],
        k: usize,
        mut each: impl FnMut(usize, &RowKeys<'_>),
    ) {
        let centroids = &self.centroids[..k];
        let per_scale = distance::key_error_per_scale(
            centroids[0].as_ref().len(),
        );

        let key = |c: usize, dot: f32| match self.metric {
            Metric::Cosine => -dot * self.term[c],
            _ => self.term[c] - 2.0 * dot,
        };

        distance::dot_rows(rows, centroids, key, |at, keys| {
            let row = rows[at];
            let keys = RowKeys {
                row,
                keys,
                norm: distance::dot(row, row).sqrt(),
                norms: &self.norm,
                per_scale,
                metric: self.metric,
            };
            each(at, &keys);
        });
    }

    /// The nearest centroid of each row by exact distance, as
    /// [`nearest_centroid`] has it, found fast: every centroid whose
    /// key ([`Self::each_keys`]), less twice its error bound, is
    /// within the best key plus twice its own, and any non-finite
    /// one, is ranked by the exact distance ([`nan_as_inf`]; ties to
    /// the lower index). Usually that is one centroid.
    pub(super) fn nearest_rows(
        &self,
        rows: &[&[f32]],
        out: &mut [usize],
    ) {
        assert_eq!(rows.len(), out.len()); // internal
        let k = self.centroids.len();
        let mut candidates = Vec::new();

        self.each_keys(rows, k, |at, keys| {
            let bound = (0..k)
                .map(|c| keys.most(c))
                .fold(f32::INFINITY, f32::min);
            candidates.clear();
            candidates
                .extend((0..k).filter(|&c| keys.can_reach(c, bound)));
            out[at] = match candidates.as_slice() {
                [only] => *only,
                _ => {
                    let mut best = (f32::NAN, candidates[0]);
                    for &c in &candidates {
                        let d = self.exact(keys.row, c);
                        if c == candidates[0]
                            || d.total_cmp(&best.0).is_lt()
                        {
                            best = (d, c);
                        }
                    }
                    best.1
                }
            };
        });
    }

    /// The `n` nearest centroids of each row by exact distance (ties
    /// to the lower index), in no order, to `each` with the row's
    /// place: [`Self::nearest_rows`]' filter, by the `n`th best key.
    pub(super) fn nearest_n_rows(
        &self,
        rows: &[&[f32]],
        n: usize,
        mut each: impl FnMut(usize, &[usize]),
    ) {
        let k = self.centroids.len();
        let n = n.clamp(1, k);
        let mut most = Vec::with_capacity(k);
        let mut candidates: Vec<usize> = Vec::with_capacity(k);

        self.each_keys(rows, k, |at, keys| {
            most.clear();
            most.extend((0..k).map(|c| keys.most(c)));
            let (_, &mut bound, _) =
                most.select_nth_unstable_by(n - 1, f32::total_cmp);
            candidates.clear();
            candidates
                .extend((0..k).filter(|&c| keys.can_reach(c, bound)));
            if candidates.len() > n {
                let mut ranked: Vec<(f32, usize)> = candidates
                    .iter()
                    .map(|&c| (self.exact(keys.row, c), c))
                    .collect();
                ranked.sort_unstable_by(|a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
                candidates.clear();
                candidates.extend(ranked[..n].iter().map(|r| r.1));
            }
            each(at, &candidates);
        });
    }
}

/// A row's keys ([`Keyed::each_keys`]), one a centroid.
pub(super) struct RowKeys<'a> {
    row: &'a [f32],
    keys: &'a [f32],
    /// `|row|`.
    norm: f32,
    norms: &'a [f32],
    per_scale: f32,
    metric: Metric,
}

impl RowKeys<'_> {
    /// Twice the error bound of centroid `c`'s key.
    fn slack(
        &self,
        c: usize,
    ) -> f32 {
        match self.metric {
            Metric::Cosine => self.cosine_slack(),
            _ => self.l2_slack(self.norms[c]),
        }
    }

    /// [`slack`](Self::slack) by cosine, for any centroid: a row
    /// whose squares underflow has no bound.
    fn cosine_slack(&self) -> f32 {
        if self.norm < distance::TINY_NORM {
            return f32::INFINITY;
        }

        2.0 * self.per_scale * self.norm
    }

    /// [`slack`](Self::slack) by L2, for a centroid of `norm`: at
    /// least above any sum of terms that underflow.
    fn l2_slack(
        &self,
        norm: f32,
    ) -> f32 {
        2.0 * (self.per_scale * (self.norm + norm).powi(2)
            + f32::MIN_POSITIVE)
    }

    /// The most centroid `c`'s exact key can be; infinite where the
    /// key overflowed.
    fn most(
        &self,
        c: usize,
    ) -> f32 {
        let most = self.keys[c] + self.slack(c);

        if most.is_finite() {
            most
        } else {
            f32::INFINITY
        }
    }

    /// Of the first `k` centroids those that can be among the two
    /// nearest, in order, to `each`: whose exact key can be as
    /// little as the second least [`most`](Self::most). In lanes,
    /// which compile to vector code: with short rows choosing takes
    /// as long as the keys do.
    pub(super) fn two_nearest(
        &self,
        k: usize,
        mut each: impl FnMut(usize),
    ) {
        const LANES: usize = 8;
        type Lanes = [f32; LANES];
        let (keys, norms) = (&self.keys[..k], &self.norms[..k]);
        let (keys, last_keys) = keys.as_chunks::<LANES>();
        let (norms, last_norms) = norms.as_chunks::<LANES>();
        // No key is found in the padding.
        let mut last = [[f32::INFINITY; LANES], [0.0; LANES]];
        last[0][..last_keys.len()].copy_from_slice(last_keys);
        last[1][..last_norms.len()].copy_from_slice(last_norms);
        let chunks = || {
            keys.iter()
                .zip(norms)
                .chain(std::iter::once((&last[0], &last[1])))
        };
        let slack = |norms: &Lanes| -> Lanes {
            match self.metric {
                Metric::Cosine => [self.cosine_slack(); LANES],
                _ => norms.map(|n| self.l2_slack(n)),
            }
        };

        let mut best = [f32::INFINITY; LANES];
        let mut second = best;
        for (keys, norms) in chunks() {
            let slack = slack(norms);
            for l in 0..LANES {
                let most = keys[l] + slack[l];
                let most = if most.is_finite() {
                    most
                } else {
                    f32::INFINITY
                };
                let less = most < best[l];
                let more = if less {
                    best[l]
                } else {
                    most
                };
                best[l] = if less {
                    most
                } else {
                    best[l]
                };
                second[l] = if more < second[l] {
                    more
                } else {
                    second[l]
                };
            }
        }
        let mut mosts = [best, second].concat();
        mosts.sort_unstable_by(f32::total_cmp);
        let bound = mosts[1];
        for (i, (keys, norms)) in chunks().enumerate() {
            let slack = slack(norms);
            let mut reach = [false; LANES];
            for l in 0..LANES {
                let least = keys[l] - slack[l];
                reach[l] = least.is_nan() || least <= bound;
            }
            if reach.contains(&true) {
                (0..LANES)
                    .filter(|&l| reach[l] && i * LANES + l < k)
                    .for_each(|l| each(i * LANES + l));
            }
        }
    }

    /// Whether centroid `c`'s exact key can be `bound` or less, or
    /// the least it can be is NaN.
    fn can_reach(
        &self,
        c: usize,
        bound: f32,
    ) -> bool {
        let least = self.keys[c] - self.slack(c);

        least.is_nan() || least <= bound
    }
}

/// Rows a step's workers together read at a time to assign by
/// groups, 12 MB at 768 dimensions: split eight ways, a group's
/// share still fills tiles.
const GROUPED_ROWS: usize = 4_096;

/// Most of them a worker reads.
const MOST_GROUPED_ROWS: usize = 1_024;

/// Those each of `workers` reads.
fn grouped_rows(workers: usize) -> usize {
    (GROUPED_ROWS / workers.max(1))
        .clamp(BLOCK_ROWS, MOST_GROUPED_ROWS)
}

/// `assign` over `vectors`' rows `sample_idx`, read `at_once` at a
/// time.
fn assign_chunk<S: Sample + ?Sized>(
    assignment: &mut [usize],
    sample_idx: &[usize],
    vectors: &S,
    dim: usize,
    at_once: usize,
    assign: impl Fn(&[&[f32]], &mut [usize]),
) {
    let mut bufs = vec![0f32; at_once.min(sample_idx.len()) * dim];

    for (slots, idx) in assignment
        .chunks_mut(at_once)
        .zip(sample_idx.chunks(at_once))
    {
        let rows: Vec<&[f32]> = idx
            .iter()
            .zip(bufs.chunks_exact_mut(dim))
            .map(|(&vi, buf)| vectors.row(vi, buf))
            .collect();
        assign(&rows, slots);
    }
}

/// The assign phase of a step: `assign` gives each row a list that
/// does not depend on the rows beside it, so any split across
/// threads gives the serial result. `parallelism <= 1` runs the
/// same loop without threads.
fn assign_step<S: Sample + ?Sized>(
    assignment: &mut [usize],
    sample_idx: &[usize],
    vectors: &S,
    dim: usize,
    parallelism: usize,
    at_once: usize,
    assign: impl Fn(&[&[f32]], &mut [usize]) + Sync,
) {
    if parallelism <= 1 {
        assign_chunk(
            assignment, sample_idx, vectors, dim, at_once, assign,
        );

        return;
    }
    let workers = parallelism.min(assignment.len()).max(1);
    let chunk_len = assignment.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        for (a_chunk, i_chunk) in assignment
            .chunks_mut(chunk_len)
            .zip(sample_idx.chunks(chunk_len))
        {
            let assign = &assign;
            scope.spawn(move || {
                assign_chunk(
                    a_chunk, i_chunk, vectors, dim, at_once, assign,
                );
            });
        }
    });
}

/// The update phase: adds the rows to their clusters' sums and
/// counts; the centroids stay. Each cluster sums its rows
/// a chunk of [`UPDATE_CHUNK_SIZE`] sample rows at a time,
/// ascending, each chunk from zero, and adds the chunks in order:
/// the bits of per-chunk sums combined in chunk order, which no
/// `parallelism` changes, in one set of sums. A chunk without a row
/// of the cluster would add +0.0 (no sum is ever -0.0): skipped.
fn update_step<S: Sample + ?Sized>(
    assignment: &[usize],
    sample_idx: &[usize],
    vectors: &S,
    clusters: &mut [Cluster],
    dim: usize,
    parallelism: usize,
) {
    let n_lists = clusters.len();
    let mut counts = vec![0u32; n_lists];
    for &c in assignment {
        counts[c] += 1;
    }
    // Each cluster's rows, ascending, back to back.
    let mut starts = Vec::with_capacity(n_lists + 1);
    let mut at = 0;
    for &n in &counts {
        starts.push(at);
        at += n as usize;
    }
    starts.push(at);
    let mut next = starts.clone();
    let mut members = vec![0u32; assignment.len()];
    for (i, &c) in assignment.iter().enumerate() {
        members[next[c]] = i as u32;
        next[c] += 1;
    }
    let chunk_of = |i: u32| i as usize / UPDATE_CHUNK_SIZE;
    let sum_clusters = |first: usize, clusters: &mut [Cluster]| {
        let mut part = vec![0f32; dim];
        let mut buf = vec![0f32; dim];
        for (c, cluster) in (first..).zip(clusters) {
            let rows = &members[starts[c]..starts[c + 1]];
            cluster.count += rows.len() as u32;
            for chunk in
                rows.chunk_by(|a, b| chunk_of(*a) == chunk_of(*b))
            {
                part.fill(0.0);
                for &i in chunk {
                    let row =
                        vectors.row(sample_idx[i as usize], &mut buf);
                    for (p, x) in part.iter_mut().zip(row) {
                        *p += x;
                    }
                }
                for (s, p) in cluster.sum.iter_mut().zip(&part) {
                    *s += p;
                }
            }
        }
    };
    if parallelism <= 1 || n_lists <= 1 {
        sum_clusters(0, clusters);
    } else {
        let share = n_lists.div_ceil(parallelism);
        thread::scope(|scope| {
            for (w, part) in clusters.chunks_mut(share).enumerate() {
                let sum_clusters = &sum_clusters;
                scope.spawn(move || sum_clusters(w * share, part));
            }
        });
    }
}

/// TEST-ONLY: the update as chunks of every cluster's sums, added in
/// chunk order: the oracle of [`update_step`]'s bits.
#[cfg(test)]
fn update_in_chunks<S: Sample + ?Sized>(
    assignment: &[usize],
    sample_idx: &[usize],
    vectors: &S,
    n_lists: usize,
    dim: usize,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut sums = vec![vec![0f32; dim]; n_lists];
    let mut counts = vec![0u32; n_lists];
    let mut buf = vec![0f32; dim];
    for (a, s) in assignment
        .chunks(UPDATE_CHUNK_SIZE)
        .zip(sample_idx.chunks(UPDATE_CHUNK_SIZE))
    {
        let mut part = vec![vec![0f32; dim]; n_lists];
        for (&c, &vi) in a.iter().zip(s) {
            counts[c] += 1;
            for (p, x) in
                part[c].iter_mut().zip(vectors.row(vi, &mut buf))
            {
                *p += x;
            }
        }
        for (sum, part) in sums.iter_mut().zip(&part) {
            for (s, p) in sum.iter_mut().zip(part) {
                *s += p;
            }
        }
    }

    (sums, counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::bounds::tests::COMPARED;
    use crate::engine::distance::{TILE_COLS, TILE_ROWS};
    use crate::engine::testkit::random_rows;

    /// Vectors whose squares underflow: the keys say nothing, and
    /// the exact distance decides.
    #[test]
    fn tiny_vectors_go_to_their_nearest_centroid() {
        for metric in [Metric::L2, Metric::Cosine] {
            for scale in [1.0, 1e-15, 1e-19, 1e-21, 1e-22] {
                let scaled = |seed: u64, n: usize| {
                    let mut rows = random_rows(seed, n, 16, 0.0);
                    rows.iter_mut()
                        .flatten()
                        .for_each(|x| *x *= scale);
                    rows
                };
                let centroids = scaled(3, 40);
                let rows = scaled(4, 64);
                let keyed = Keyed::new(centroids.clone(), metric);
                let refs: Vec<&[f32]> =
                    rows.iter().map(Vec::as_slice).collect();
                let mut got = vec![0; rows.len()];
                keyed.nearest_rows(&refs, &mut got);
                for (row, &got) in rows.iter().zip(&got) {
                    let want = (0..centroids.len())
                        .min_by(|&a, &b| {
                            keyed
                                .exact(row, a)
                                .total_cmp(&keyed.exact(row, b))
                        })
                        .unwrap();
                    assert_eq!(got, want, "{metric:?}, {scale}");
                }
            }
        }
    }

    /// As a build trains.
    fn config(
        dim: usize,
        n_lists: u32,
        metric: Metric,
        parallelism: usize,
    ) -> TrainConfig {
        TrainConfig {
            dim,
            n_lists,
            metric,
            parallelism,
            iterations: MAX_ITERATIONS,
            grouped_from: groups::MIN_LISTS,
        }
    }

    /// The centroids, owned.
    fn owned(training: &Training) -> Vec<Vec<f32>> {
        training
            .clusters
            .iter()
            .map(|c| c.centroid.clone())
            .collect()
    }

    /// [`update_step`] on `n_lists` empty clusters: their sums and
    /// counts.
    fn updated(
        assignment: &[usize],
        sample_idx: &[usize],
        vectors: &[&[f32]],
        n_lists: usize,
        dim: usize,
        parallelism: usize,
    ) -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut clusters = vec![Cluster::at(vec![0.0; dim]); n_lists];
        update_step(
            assignment,
            sample_idx,
            vectors,
            &mut clusters,
            dim,
            parallelism,
        );

        clusters.into_iter().map(|c| (c.sum, c.count)).unzip()
    }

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

    /// Seed-dependent: random initialization can put two centroids
    /// in one cluster, which Lloyd's iterations need not undo. The
    /// seed picks a run that doesn't.
    #[test]
    fn recovers_well_separated_clusters() {
        let data = make_clustered_data(1);
        let km = KMeans::train(&data, 2, 4, Metric::L2, 2, 0);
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

    /// Memory that is not to be had is `None`, not an abort: with
    /// Postgres an abort restarts the server.
    #[test]
    fn centroids_the_memory_cannot_hold_are_refused() {
        assert!(try_zeros(usize::MAX / 8).is_none());
        assert_eq!(try_zeros(3), Some(vec![0.0; 3]));
        let row = [3.0, 4.0];
        let cluster = Cluster::try_at(Metric::Cosine, &row).unwrap();
        assert_eq!(
            cluster.centroid,
            in_index_space(Metric::Cosine, row.to_vec())
        );
        assert_eq!((cluster.sum, cluster.count), (vec![0.0; 2], 0));
    }

    /// Training starts on no centroid or sum the memory refuses,
    /// whichever it is.
    #[test]
    fn training_the_memory_refuses_does_not_start() {
        let data = make_clustered_data(2);
        let mut rows: Vec<&[f32]> =
            data.iter().map(Vec::as_slice).collect();
        let config = || TrainConfig {
            dim: 2,
            n_lists: 4,
            metric: Metric::L2,
            parallelism: 1,
            iterations: 3,
            grouped_from: usize::MAX,
        };
        let mut train = |given| {
            REFUSE_ZEROS_AFTER.set(given);
            let trained = KMeans::try_train_batches(
                rows.as_mut_slice(),
                config(),
                SplitMix64::new(3),
                || {},
                |_| false,
            );
            REFUSE_ZEROS_AFTER.set(None);

            trained.map(|km| km.centroids.len())
        };
        // Four centroids and their sums.
        for given in 0..8 {
            assert_eq!(train(Some(given)), None, "{given} given");
        }
        assert_eq!(train(Some(8)), Some(4));
        assert_eq!(train(None), Some(4));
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

    /// `vectors.len() > MAX_BATCH_ROWS` with `n_lists` in between:
    /// the clamp, tested directly ([`clamp_n_lists`]).
    #[test]
    fn clamp_n_lists_bounds_to_sample_size_not_vector_count() {
        assert_eq!(
            clamp_n_lists(500_000, MAX_BATCH_ROWS),
            MAX_BATCH_ROWS
        );
        assert_eq!(clamp_n_lists(50, MAX_BATCH_ROWS), 50);
        assert_eq!(clamp_n_lists(0, MAX_BATCH_ROWS), 1);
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

        let update = |parallelism| {
            updated(
                &assignment,
                &sample_idx,
                data,
                n_lists,
                3,
                parallelism,
            )
        };
        let (serial_sums, serial_counts) = update(0);

        for parallelism in [1, 2, 3, 4, 7] {
            let (sums, counts) = update(parallelism);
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

    /// One set of sums gives the bits of chunked sums added in chunk
    /// order: several chunks, an empty list, magnitudes that show
    /// the order.
    #[test]
    fn the_update_sums_the_bits_the_chunked_reduction_does() {
        let (n, dim, n_lists) = (2 * UPDATE_CHUNK_SIZE + 77, 8, 13);
        let mut rng = SplitMix64::new(17);
        let rows: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        let e = rng.next_bounded(8) as i32 - 4;
                        (rng.next_f32() - 0.5) * 10f32.powi(e)
                    })
                    .collect()
            })
            .collect();
        // List 12 is left empty.
        let assignment: Vec<usize> =
            (0..n).map(|_| rng.next_bounded(12) as usize).collect();
        let mut sample_idx: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut sample_idx);
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let refs = refs.as_slice();
        let (want, want_counts) = update_in_chunks(
            &assignment,
            &sample_idx,
            refs,
            n_lists,
            dim,
        );
        assert_eq!(want_counts[12], 0);

        for parallelism in [0, 1, 3, 8] {
            let (sums, counts) = updated(
                &assignment,
                &sample_idx,
                refs,
                n_lists,
                dim,
                parallelism,
            );
            assert_eq!(counts, want_counts);
            let bits = |s: &[Vec<f32>]| -> Vec<u32> {
                s.iter().flatten().map(|x| x.to_bits()).collect()
            };
            assert_eq!(bits(&sums), bits(&want), "{parallelism}");
        }
    }

    /// However many workers, they hold the rows the memory counts:
    /// a worker's few besides.
    #[test]
    fn the_rows_assigned_by_groups_at_a_time_are_counted() {
        for workers in 0..=GROUPED_ROWS / BLOCK_ROWS {
            let each = grouped_rows(workers);
            assert!(each >= BLOCK_ROWS, "{workers}");
            assert!(workers * each <= GROUPED_ROWS, "{workers}");
        }
        assert_eq!(grouped_rows(4), MOST_GROUPED_ROWS);
        let lists = groups::MIN_LISTS;
        let more =
            scratch_bytes(lists, 7) - scratch_bytes(lists - 1, 7);
        assert_eq!(more, ((GROUPED_ROWS + 2) * 7 * 4) as u64);
    }

    /// A batch fits the memory given, between the floor of
    /// [`MIN_ROWS_PER_LIST`] a list and every live row.
    #[test]
    fn a_batch_shrinks_to_fit_down_to_its_floor() {
        let gb = 1u64 << 30;
        assert_eq!(batch_size(5_000, 71, 768, 3_072, gb), 5_000);
        assert_eq!(
            batch_size(10_000_000, 3_163, 768, 3_072, 4 * gb),
            MAX_BATCH_ROWS
        );
        let mb64 = 64u64 << 20;
        let free = mb64 - scratch_bytes(1_000, 768);
        assert_eq!(bytes_per_row(3_072), 3_100);
        assert_eq!(
            batch_size(1_000_000, 1_000, 768, 3_072, mb64),
            (free / 3_100) as usize
        );
        assert_eq!(
            batch_size(10_000_000, 3_163, 768, 3_072, mb64),
            31_630
        );
        assert_eq!(batch_size(20, 71, 768, 3_072, 0), 20);
    }

    /// The blocked search picks the centroid exact distances do: 37
    /// dimensions (a lane tail), 7 centroids (a short last group), 23
    /// rows (a short last tile).
    #[test]
    fn blocked_assignment_picks_the_exact_nearest_centroid() {
        let rows = random_rows(1, 23, 37, 0.0);
        let centroids = random_rows(2, 7, 37, 0.0);
        let km = KMeans { centroids };
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let mut blocked = vec![0; refs.len()];
            km.assign_rows(&refs, metric, &mut blocked);
            let exact: Vec<usize> =
                refs.iter().map(|r| km.assign(r, metric)).collect();
            assert_eq!(blocked, exact, "{metric:?}");
        }
    }

    fn assert_blocked_is_exact(
        rows: &[Vec<f32>],
        centroids: Vec<Vec<f32>>,
        what: &str,
    ) {
        let km = KMeans { centroids };
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let mut blocked = vec![0; refs.len()];
            km.assign_rows(&refs, metric, &mut blocked);
            let exact: Vec<usize> =
                refs.iter().map(|r| km.assign(r, metric)).collect();
            assert_eq!(blocked, exact, "{what}, {metric:?}");
        }
    }

    /// Every size of the last centroid group, and fewer centroids
    /// than one group.
    #[test]
    fn blocked_assignment_is_exact_for_any_centroid_count() {
        let rows = random_rows(15, 9, 20, 0.0);

        for k in 1..=2 * TILE_COLS + 1 {
            assert_blocked_is_exact(
                &rows,
                random_rows(16, k, 20, 0.0),
                &format!("{k} centroids"),
            );
        }
    }

    /// Every size of the last block and of its last tile, past
    /// whole blocks, with a short last centroid group.
    #[test]
    fn blocked_assignment_is_exact_for_any_row_count() {
        let rows =
            random_rows(17, 2 * BLOCK_ROWS + TILE_ROWS, 20, 0.0);
        let centroids = random_rows(18, TILE_COLS + 1, 20, 0.0);

        for n in 1..=rows.len() {
            assert_blocked_is_exact(
                &rows[..n],
                centroids.clone(),
                &format!("{n} rows"),
            );
        }
    }

    /// Data far from the origin: `|c|^2 - 2 x.c` rounds by far more
    /// than the distances between centroids, and the exact distance
    /// decides.
    #[test]
    fn blocked_assignment_is_exact_far_from_the_origin() {
        assert_blocked_is_exact(
            &random_rows(11, 40, 768, 1000.0),
            random_rows(12, 25, 768, 1000.0),
            "offset 1000",
        );
    }

    /// Components past `f32`'s square root overflow the keys (NaN,
    /// whatever its sign bit), and zero centroids tie under cosine:
    /// the exact distance decides, NaN last, ties to the lower index.
    #[test]
    fn blocked_assignment_is_exact_for_overflow_and_zero_centroids() {
        let mut rows = random_rows(13, 9, 16, 0.0);
        rows.push(vec![1e19; 16]);
        rows.push(vec![-1e19; 16]);
        rows.push(vec![0.0; 16]);
        let mut centroids = random_rows(14, 4, 16, 0.0);
        centroids.insert(1, vec![0.0; 16]);
        centroids.push(vec![0.0; 16]);
        centroids.push(vec![3e19; 16]);
        assert_blocked_is_exact(
            &rows,
            centroids,
            "overflow and zeros",
        );
    }

    /// A row's centroid does not depend on the rows beside it: the
    /// split across threads cannot change the index.
    #[test]
    fn a_row_is_assigned_alike_in_any_tile() {
        let rows = random_rows(3, 11, 20, 0.0);
        let km = KMeans {
            centroids: random_rows(4, 5, 20, 0.0),
        };
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let mut together = vec![0; refs.len()];
        km.assign_rows(&refs, Metric::L2, &mut together);

        for (i, row) in refs.iter().enumerate() {
            let mut alone = [0];
            km.assign_rows(&[row], Metric::L2, &mut alone);
            assert_eq!(alone[0], together[i], "row {i}");
        }
    }

    /// `u32::MAX` rows, the most a native index holds (`build/`):
    /// a permutation of their row numbers would take 34 GB.
    #[test]
    fn sample_of_the_largest_table_takes_memory_in_its_size() {
        let rows = u32::MAX as usize;
        let (sample, _) = draw_sample(rows, MAX_BATCH_ROWS, 3);
        assert_eq!(sample.len(), MAX_BATCH_ROWS);
        assert!(sample.iter().all(|&r| r < rows));
        let mut sorted = sample.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), MAX_BATCH_ROWS, "distinct");
    }

    /// Initialization takes the sample's first rows: each row must
    /// lead it equally often, not the lowest row numbers.
    #[test]
    fn every_row_leads_the_sample_equally_often() {
        const ROWS: usize = 10;
        const SEEDS: u64 = 20_000;
        let mut first = [0u32; ROWS];
        for seed in 0..SEEDS {
            first[draw_sample(ROWS, MAX_BATCH_ROWS, seed).0[0]] += 1;
        }
        // Expected 2000 each, standard deviation ~42.
        let expected = (SEEDS / ROWS as u64) as u32;
        for (row, &n) in first.iter().enumerate() {
            assert!(
                n.abs_diff(expected) < 250,
                "row {row} led {n} of {SEEDS} samples"
            );
        }
        let (sample, _) =
            draw_sample(MAX_BATCH_ROWS * 2, MAX_BATCH_ROWS, 1);
        assert!(
            !sample.is_sorted(),
            "the sample is drawn ascending and must be shuffled"
        );
    }

    /// Up to `MAX_BATCH_ROWS` rows the sample is every row.
    #[test]
    fn a_small_table_is_sampled_whole() {
        for rows in [0, 1, 2, 1_000, MAX_BATCH_ROWS] {
            let (mut sample, _) =
                draw_sample(rows, MAX_BATCH_ROWS, 9);
            sample.sort_unstable();
            assert_eq!(sample, (0..rows).collect::<Vec<_>>());
        }
    }

    #[test]
    fn the_full_sample_is_a_batch_or_250_rows_a_list() {
        assert_eq!(full_sample(5_000, 71), 5_000);
        assert_eq!(full_sample(100_000, 317), 100_000);
        assert_eq!(full_sample(160_000, 400), MAX_BATCH_ROWS);
        assert_eq!(full_sample(1_000_000, 1_000), 250_000);
        assert_eq!(full_sample(100_000_000, 10_000), 2_500_000);
        assert_eq!(full_sample(300_000, 0), MAX_BATCH_ROWS);
        // More lists than rows: every row.
        assert_eq!(full_sample(300_000, u32::MAX), 300_000);
        // No more lists than a batch trains.
        assert_eq!(
            full_sample(usize::MAX, 1_000_000),
            ROWS_PER_LIST * MAX_BATCH_ROWS
        );
    }

    /// `data` in [`draw_sample`]'s order, in batches of `rows`,
    /// trained as a build trains them.
    fn train_in_batches(
        data: &[Vec<f32>],
        rows: usize,
        k: u32,
        metric: Metric,
        parallelism: usize,
    ) -> Vec<Vec<f32>> {
        let (idx, rng) = draw_sample(data.len(), data.len(), 7);
        let mut batches = idx
            .chunks(rows)
            .map(|b| b.iter().map(|&i| data[i].as_slice()).collect());
        let mut batch: Vec<&[f32]> = batches.next().expect("a batch");

        KMeans::train_batches(
            &mut batch,
            config(data[0].len(), k, metric, parallelism),
            rng,
            || {},
            |batch| batches.next().map(|b| *batch = b).is_some(),
        )
        .centroids
    }

    /// `parallelism` never changes the centroids of a sample in
    /// batches either, each past [`UPDATE_CHUNK_SIZE`] rows, the
    /// last a short one.
    #[test]
    fn parallelism_never_changes_centroids_trained_in_batches() {
        let data = make_larger_clustered_data(41);
        let bits = |c: Vec<Vec<f32>>| -> Vec<u32> {
            c.iter().flatten().map(|x| x.to_bits()).collect()
        };

        for metric in [Metric::L2, Metric::Cosine] {
            let train = |p| {
                bits(train_in_batches(&data, 2_500, 12, metric, p))
            };
            let serial = train(0);
            for parallelism in [1, 3, 8] {
                assert_eq!(
                    train(parallelism),
                    serial,
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
        // Premise: batches train other centroids than one of
        // every row does.
        let one =
            train_in_batches(&data, data.len(), 12, Metric::L2, 0);
        let several =
            train_in_batches(&data, 2_500, 12, Metric::L2, 0);
        assert_ne!(one, several);
    }

    /// A sample of one batch trains as [`KMeans::train_sample`]
    /// trains it, and an empty batch after it changes nothing.
    #[test]
    fn one_batch_trains_as_the_sample_does() {
        let data = make_larger_clustered_data(43);
        let refs: Vec<&[f32]> =
            data.iter().map(Vec::as_slice).collect();
        let rng = || draw_sample(refs.len(), refs.len(), 3).1;
        let config = config(3, 9, Metric::L2, 0);
        let want =
            KMeans::train_sample(refs.as_slice(), config, rng());

        for empties in [0, 2] {
            let mut left = empties;
            let mut batch = refs.clone();
            let got = KMeans::train_batches(
                &mut batch,
                config,
                rng(),
                || {},
                |batch| {
                    batch.clear();
                    left -= usize::from(left > 0);

                    left > 0
                },
            );
            assert_eq!(got.centroids, want.centroids, "{empties}");
        }
    }

    /// A mini-batch step leaves each centroid the mean of every
    /// row assigned to it so far: the first batch's, as Lloyd's
    /// last iteration assigned them, and the step's, by their
    /// nearest centroid before it. Against sums in `f64`.
    #[test]
    fn a_step_leaves_each_centroid_the_mean_of_its_rows_so_far() {
        let data = make_larger_clustered_data(31);
        let refs: Vec<&[f32]> =
            data.iter().map(Vec::as_slice).collect();
        let (first, second) = refs.split_at(2_500);
        let (dim, k) = (3, 12);

        for metric in [Metric::L2, Metric::Cosine] {
            let rng = draw_sample(refs.len(), refs.len(), 5).1;
            let config = TrainConfig {
                iterations: 1,
                ..config(dim, k as u32, metric, 0)
            };
            let mut training = Training::start(first, config, rng);
            let init = owned(&training);
            training.iterate(first, || {}, false);
            let mut sums = vec![[0f64; 3]; k];
            let mut counts = vec![0usize; k];
            let mut add =
                |rows: &[&[f32]], centroids: &[Vec<f32>]| {
                    for row in rows {
                        let c = nearest_centroid(
                            row,
                            centroids,
                            metric.partition(),
                        );
                        counts[c] += 1;
                        for (s, &x) in sums[c].iter_mut().zip(*row) {
                            *s += f64::from(x);
                        }
                    }
                    let means: Vec<Vec<f32>> = sums
                        .iter()
                        .zip(&counts)
                        .map(|(s, &n)| {
                            let mut mean: Vec<f32> = s
                                .iter()
                                .map(|x| (x / n as f64) as f32)
                                .collect();
                            if metric == Metric::Cosine {
                                distance::normalize(&mut mean);
                            }

                            mean
                        })
                        .collect();
                    assert!(
                        counts.iter().all(|&n| n > 0),
                        "premise, no cluster restarts"
                    );

                    means
                };
            let close = |got: &[Vec<f32>], want: &[Vec<f32>]| {
                for (g, w) in
                    got.iter().flatten().zip(want.iter().flatten())
                {
                    assert!(
                        (g - w).abs() <= 1e-3,
                        "{metric:?}: {g}, {w}"
                    );
                }
            };
            let after_first = add(first, &init);
            let before = owned(&training);
            close(&before, &after_first);
            training.step(second, &mut || {});
            let after_second = add(second, &before);
            let after = owned(&training);
            close(&after, &after_second);
            assert_ne!(after, before);
        }
    }

    /// Lloyd's iterations leave the centroids that comparing every
    /// row with every one of them does, to the bit, in fewer
    /// comparisons: on uniform rows, some of them copies, so that
    /// clusters empty and restart.
    #[test]
    fn iterations_train_as_comparing_every_centroid_does() {
        let mut rows = random_rows(21, 1_500, 12, 0.0);
        // Copies: centroids that start equal leave empty clusters.
        for i in 0..300 {
            rows[i * 5] = rows[i % 7].clone();
        }
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let sample = refs.as_slice();
        let idx: Vec<usize> = (0..sample.len()).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for (k, parallelism) in [(150, 0), (150, 3), (7, 2)] {
                let start = || {
                    Training::start(
                        sample,
                        config(12, k, metric, parallelism),
                        SplitMix64::new(4),
                    )
                };
                let (mut got, mut want) = (start(), start());
                COMPARED.set(0);
                got.iterate(sample, || {}, false);
                let compared = COMPARED.get();
                let every =
                    sample.len() * k as usize * MAX_ITERATIONS;
                // Threads count their own.
                if parallelism == 0 {
                    assert!(
                        (every / 10..every * 9 / 10)
                            .contains(&compared),
                        "{metric:?}: {compared} of {every}"
                    );
                }
                let mut restarts = 0;
                for _ in 0..MAX_ITERATIONS {
                    let before = owned(&want);
                    let lists: Vec<usize> = sample
                        .iter()
                        .map(|row| {
                            nearest_centroid(
                                row,
                                &before,
                                metric.partition(),
                            )
                        })
                        .collect();
                    // Not by `clear`, which `iterate` goes by.
                    for c in &mut want.clusters {
                        c.sum.fill(0.0);
                        c.count = 0;
                    }
                    let restarted = want.update(
                        &lists,
                        &idx,
                        sample,
                        |_, _, _| (),
                    );
                    restarts += usize::from(restarted);
                }
                assert!(restarts > 0 || k == 7, "premise");
                assert_eq!(
                    owned(&got),
                    owned(&want),
                    "{metric:?}, {k} lists"
                );
            }
        }
    }

    /// From `grouped_from` lists on, a step moves the centroids to
    /// the means of the rows as [`Groups`] assigns them, whatever
    /// the parallelism, and below it as their nearest centroids do.
    #[test]
    fn a_step_over_many_lists_assigns_by_groups() {
        let rows = random_rows(22, 3_000, 16, 0.0);
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let (first, second) = refs.split_at(500);
        let k = 400;

        for metric in [Metric::L2, Metric::Cosine] {
            let trained = |grouped_from, parallelism| {
                let mut training = Training::start(
                    first,
                    TrainConfig {
                        iterations: 2,
                        grouped_from,
                        ..config(16, k as u32, metric, parallelism)
                    },
                    SplitMix64::new(4),
                );
                training.iterate(first, || {}, true);

                training
            };
            let step = |grouped_from, parallelism| {
                let mut training = trained(grouped_from, parallelism);
                training.step(second, &mut || {});

                owned(&training)
            };
            let by = |grouped: bool| {
                let mut training = trained(k, 0);
                let km = KMeans {
                    centroids: owned(&training),
                };
                let mut lists = vec![0; second.len()];
                if grouped {
                    Groups::new(
                        &km.centroids,
                        groups::default_groups(k),
                        metric,
                        training.rng.next_u64(),
                        0,
                    )
                    .assign_rows(
                        second,
                        groups::SEARCHED,
                        &mut lists,
                    );
                } else {
                    km.assign_rows(second, metric, &mut lists);
                }
                let idx: Vec<usize> = (0..second.len()).collect();
                training.update(&lists, &idx, second, |_, _, _| ());

                owned(&training)
            };
            let (grouped, every) = (by(true), by(false));
            assert_ne!(grouped, every, "premise, {metric:?}");
            for parallelism in [0, 1, 3] {
                assert!(step(k, parallelism) == grouped);
                assert!(step(k + 1, parallelism) == every);
            }
        }
    }

    /// A step asks for a cancel before it assigns the batch's rows,
    /// and during the clustering of its centroids as that alone
    /// does.
    #[test]
    fn a_step_ticks_as_it_makes_its_groups() {
        let rows = random_rows(23, 500, 8, 0.0);
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let (first, second) = refs.split_at(200);
        let start = |grouped_from| {
            Training::start(
                first,
                TrainConfig {
                    grouped_from,
                    ..config(8, 100, Metric::L2, 0)
                },
                SplitMix64::new(4),
            )
        };
        let ticks = |grouped_from| {
            let mut ticks = 0;
            start(grouped_from).step(second, &mut || ticks += 1);

            ticks
        };
        let mut grouping = 0;
        Groups::ticking(
            &owned(&start(100)),
            groups::default_groups(100),
            Metric::L2,
            SplitMix64::new(4).next_u64(),
            0,
            &mut || grouping += 1,
        );
        assert!(grouping > 0, "premise");
        assert_eq!(ticks(101), 1);
        assert_eq!(ticks(100), grouping + 1);
    }

    /// Training's cancel check runs in the step of each batch past
    /// the first.
    #[test]
    fn training_ticks_in_a_later_batch() {
        use std::cell::{Cell, RefCell};

        let rows = random_rows(24, 500, 8, 0.0);
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        let (first, second) = refs.split_at(200);
        let ticks = Cell::new(0);
        let before_next = RefCell::new(Vec::new());
        KMeans::train_batches(
            &mut first.to_vec(),
            config(8, 10, Metric::L2, 0),
            SplitMix64::new(4),
            || ticks.set(ticks.get() + 1),
            |batch| {
                before_next.borrow_mut().push(ticks.get());
                *batch = second.to_vec();

                before_next.borrow().len() == 1
            },
        );
        let before_next = before_next.into_inner();
        assert_eq!(before_next.len(), 2, "premise: one more batch");
        assert!(before_next[1] > before_next[0], "{before_next:?}");
    }

    /// A cluster no row was assigned to yet restarts at a row of
    /// the step's batch.
    #[test]
    fn a_cluster_empty_so_far_restarts_in_the_batch() {
        let rows = [[1.0f32, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let batch: Vec<&[f32]> =
            rows.iter().map(|r| r.as_slice()).collect();
        let mut training = Training {
            clusters: vec![
                Cluster::at(vec![0.0, 0.0]),
                Cluster::at(vec![100.0, 100.0]),
            ],
            rng: SplitMix64::new(1),
            config: config(2, 2, Metric::L2, 0),
        };
        training.step(&batch, &mut || {});
        let (near, far) =
            (&training.clusters[0], &training.clusters[1]);
        assert_eq!([near.count, far.count], [3, 0]);
        let third = 2.0 / 3.0;
        assert!((near.centroid[0] - third).abs() < 1e-6);
        assert!(rows.iter().any(|r| r[..] == far.centroid));
    }

    /// A step's means carry the iterations' rows, so there is one
    /// at least.
    #[test]
    #[should_panic(expected = "no k-means iteration")]
    fn training_without_an_iteration_is_refused() {
        let mut batch: Vec<&[f32]> = vec![&[0.0, 1.0]];
        KMeans::train_batches(
            &mut batch,
            TrainConfig {
                iterations: 0,
                ..config(2, 1, Metric::L2, 0)
            },
            SplitMix64::new(1),
            || {},
            |_| false,
        );
    }

    /// Stopping at a fixed point gives the centroids every
    /// iteration would, on data that converges early and on data that
    /// does not, for both metrics.
    #[test]
    fn stopping_early_changes_no_centroid() {
        for (data, k) in [
            (make_clustered_data(1), 4),
            (make_larger_clustered_data(7), 16),
            (random_rows(9, 2_000, 12, 0.0), 30),
        ] {
            let refs: Vec<&[f32]> =
                data.iter().map(Vec::as_slice).collect();
            let dim = refs[0].len();
            for metric in [Metric::L2, Metric::Cosine] {
                let train = |stop_early| {
                    let (_, rng) =
                        draw_sample(refs.len(), MAX_BATCH_ROWS, 5);
                    KMeans::train_until(
                        refs.as_slice(),
                        config(dim, k, metric, 0),
                        rng,
                        stop_early,
                    )
                    .centroids
                };
                assert_eq!(train(true), train(false), "{metric:?}");
            }
        }
    }
}
