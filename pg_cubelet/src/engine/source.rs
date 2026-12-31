//! Where the build's rows come from between its passes: the blocks
//! its count reads, the batches its scan encodes, the rows it holds
//! when the table fits, and the samples it takes by place among the
//! live rows. The rows a center is taken of are kept by Waterman's
//! algorithm R, as given in Vitter, "Random Sampling with a
//! Reservoir", ACM TOMS 1985.
//! Clean-room from the paper: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::Arc;

use super::calibrate::Tid;
use super::distance;
use super::metric::Metric;
use super::rng::{SplitMix64, domain};
use super::rows::{Fit, Held, Sample};

/// Blocks a count first reads at random (1.6 GB of pages): one that
/// comes up short reads more (`build::next_draw`).
pub(crate) const COUNT_BLOCKS: u32 = 200_000;

/// `count` distinct blocks of `blocks`, ascending, seeded.
pub(crate) fn draw_blocks(
    blocks: u32,
    count: u32,
    seed: u64,
) -> Vec<u32> {
    SplitMix64::for_domain(seed, domain::BLOCKS)
        .distinct(blocks as usize, count.min(blocks) as usize)
}

/// `(start, count)` of each run of adjacent blocks.
pub(crate) fn runs(blocks: &[u32]) -> Vec<(u32, u32)> {
    blocks
        .chunk_by(|a, b| b - a == 1)
        .map(|r| (r[0], r.len() as u32))
        .collect()
}

/// Rows with a vector a pass saw, and the live ones among them: the
/// samples are drawn from these by their place in scan order.
#[derive(Clone, Copy, Default)]
pub(crate) struct Count {
    pub(crate) rows_seen: u64,
    pub(crate) live_seen: u64,
}

impl Count {
    pub(crate) fn add(
        &mut self,
        alive: bool,
    ) {
        self.rows_seen += 1;
        self.live_seen += u64::from(alive);
    }

    /// `(rows, live)` of the table, scaled up from `read` of `total`
    /// blocks.
    pub(crate) fn table(
        &self,
        read: u32,
        total: u32,
    ) -> (u64, u64) {
        if read >= total || read == 0 {
            return (self.rows_seen, self.live_seen);
        }
        let scale = |n: u64| {
            (u128::from(n) * u128::from(total))
                .div_ceil(u128::from(read)) as u64
        };

        (scale(self.rows_seen), scale(self.live_seen))
    }
}

/// A row as the encoder takes it (its vector is in the batch).
#[derive(Clone, Copy)]
pub(crate) struct BatchRow {
    pub(crate) tid: Tid,
    pub(crate) fval: i64,
    pub(crate) fnull: bool,
    pub(crate) alive: bool,
}

/// What [`HeldRows::push`] did with a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Push {
    Held,
    /// The row is past the limit.
    OverLimit,
    /// The system refused the memory of a batch.
    NoMemory,
}

/// Rows and their vectors, `dim` components a row.
pub(crate) struct Batch {
    dim: usize,
    vectors: Vec<f32>,
    rows: Vec<BatchRow>,
}

impl Batch {
    /// Room for `rows` rows: grown as they come, a batch could take
    /// twice its [`Self::row_bytes`].
    pub(crate) fn with_capacity(
        dim: usize,
        rows: usize,
    ) -> Batch {
        Batch {
            dim,
            vectors: Vec::with_capacity(rows * dim),
            rows: Vec::with_capacity(rows),
        }
    }

    /// [`with_capacity`](Self::with_capacity), `None` where the
    /// memory is not to be had: a failed allocation aborts the
    /// backend, and the server restarts.
    pub(crate) fn try_with_capacity(
        dim: usize,
        rows: usize,
    ) -> Option<Batch> {
        let mut vectors = Vec::new();
        vectors.try_reserve_exact(rows.checked_mul(dim)?).ok()?;
        let mut held = Vec::new();
        held.try_reserve_exact(rows).ok()?;

        Some(Batch {
            dim,
            vectors,
            rows: held,
        })
    }

    /// What a row holds: its vector and its `BatchRow` (24 bytes).
    pub(crate) fn row_bytes(dim: usize) -> u64 {
        (dim * size_of::<f32>() + size_of::<BatchRow>()) as u64
    }

    pub(crate) fn push(
        &mut self,
        row: BatchRow,
        vector: &[f32],
    ) {
        // A short one would shift every later row.
        assert_eq!(vector.len(), self.dim, "pg_cubelet: a row's dim");
        self.vectors.extend_from_slice(vector);
        self.rows.push(row);
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn rows(&self) -> &[BatchRow] {
        &self.rows
    }

    pub(crate) fn vectors(&self) -> Vec<&[f32]> {
        self.vectors.chunks_exact(self.dim.max(1)).collect()
    }

    pub(crate) fn clear(&mut self) {
        self.vectors.clear();
        self.rows.clear();
    }
}

/// The table's rows as batches of `batch_rows`, while they fit
/// `limit` bytes.
pub(crate) struct HeldRows {
    dim: usize,
    batch_rows: usize,
    limit: u64,
    bytes: u64,
    batches: Vec<Batch>,
}

impl HeldRows {
    pub(crate) fn new(
        dim: usize,
        batch_rows: usize,
        limit: u64,
    ) -> HeldRows {
        HeldRows {
            dim,
            batch_rows: batch_rows.max(1),
            limit,
            bytes: 0,
            batches: Vec::new(),
        }
    }

    /// Holds the row, unless it passes the limit or the memory
    /// for it is not to be had: drop the rows then.
    pub(crate) fn push(
        &mut self,
        row: BatchRow,
        vector: &[f32],
    ) -> Push {
        let bytes = self.bytes + Batch::row_bytes(self.dim);
        if bytes > self.limit {
            return Push::OverLimit;
        }
        match self.batches.last_mut() {
            Some(b) if b.len() < self.batch_rows => {
                b.push(row, vector)
            }
            _ => {
                let Some(mut b) = Batch::try_with_capacity(
                    self.dim,
                    self.batch_rows,
                ) else {
                    return Push::NoMemory;
                };
                b.push(row, vector);
                self.batches.push(b);
            }
        }
        self.bytes = bytes;

        Push::Held
    }

    /// Bytes held.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn batches(&self) -> &[Batch] {
        &self.batches
    }
}

/// Live rows the count keeps at random, whose median is the center
/// the rows of an E3M4 sample are held less: drawn from every
/// block the count reads, not its first rows, which can lie apart
/// from the rest. 256 put it off the table's median by about a
/// thirteenth of the rows' distance from it, in a kB a dimension
/// while the count runs.
pub(crate) const CENTER_ROWS: usize = 256;

/// [`CENTER_ROWS`] of the live rows offered, each as likely: a
/// reservoir (algorithm R), which reads a row only to keep it.
pub(crate) struct Reservoir {
    rows: Vec<Vec<f32>>,
    dim: usize,
    /// Keeps each row normalized, as [`Sampler`] does.
    unit: bool,
    seen: u64,
    rng: SplitMix64,
}

impl Reservoir {
    /// Of rows of `dim` components, normalized if `unit`.
    pub(crate) fn new(
        seed: u64,
        dim: usize,
        unit: bool,
    ) -> Reservoir {
        Reservoir {
            rows: Vec::with_capacity(CENTER_ROWS),
            dim,
            unit,
            seen: 0,
            rng: SplitMix64::for_domain(seed, domain::CENTER),
        }
    }

    /// The next live row: `read` only if it is kept.
    pub(crate) fn offer(
        &mut self,
        read: impl FnOnce() -> Vec<f32>,
    ) {
        self.seen += 1;
        if self.rows.len() < CENTER_ROWS {
            let row = self.read_row(read);
            self.rows.push(row);

            return;
        }
        // A table past `u32::MAX` rows is refused once counted.
        let bound = u32::try_from(self.seen).unwrap_or(u32::MAX);
        let at = self.rng.next_bounded(bound) as usize;
        if at < CENTER_ROWS {
            self.rows[at] = self.read_row(read);
        }
    }

    /// `read`'s row, of `dim` components.
    fn read_row(
        &self,
        read: impl FnOnce() -> Vec<f32>,
    ) -> Vec<f32> {
        let mut row = read();
        // internal: a column's rows are of its dimensions.
        assert_eq!(row.len(), self.dim, "pg_cubelet: a row's length");
        if self.unit {
            distance::normalize(&mut row);
        }

        row
    }

    /// The median of the rows kept, a component at a time: the
    /// origin for none. Not their mean, which a few huge rows pull
    /// so far off that it takes no offset off the rest.
    pub(crate) fn center(&self) -> Arc<[f32]> {
        let n = self.rows.len();
        if n == 0 {
            return vec![0.0; self.dim].into();
        }
        let mut column = vec![0f32; n];

        (0..self.dim)
            .map(|d| {
                for (x, row) in column.iter_mut().zip(&self.rows) {
                    *x = row[d];
                }
                column.sort_unstable_by(f32::total_cmp);

                // Halved first: finite.
                column[(n - 1) / 2] / 2.0 + column[n / 2] / 2.0
            })
            .collect()
    }
}

/// Takes a [`Sampler`]'s rows past the first batch.
pub(crate) trait SpillSink {
    /// The sample's row at `place`, past the first batch: the one
    /// row of `row`, held as the batch is. The sampler reuses `row`
    /// for the next: a sink copies what it keeps.
    fn put(
        &mut self,
        place: usize,
        row: &Sample,
    );
}

/// What a [`Sampler`] took: the k-means sample's first batch and
/// the query rows.
pub(crate) type Filled = (Sample, Vec<(Tid, Vec<f32>)>);

/// Takes the k-means rows and calibration's query rows out of a pass
/// over the live rows, by ordinal.
pub(crate) struct Sampler {
    /// `(ordinal, place)` of the k-means rows, by ordinal.
    train: Vec<(usize, usize)>,
    next_train: usize,
    /// Each place's ordinal ([`super::kmeans::draw_sample`]'s order).
    places: Vec<usize>,
    /// Ordinals of the query rows, ascending
    /// ([`super::calibrate::sample_rows`] returns them so).
    queries: Vec<u32>,
    next_query: usize,
    /// `(ordinal, rank)` of the spare query rows, by ordinal.
    spares: Vec<(u32, usize)>,
    next_spare: usize,
    /// Those read that can be queries, each with its rank.
    found_spares: Vec<(usize, (Tid, Vec<f32>))>,
    /// Query rows left out.
    queries_left_out: usize,
    /// Live rows offered so far.
    seen: usize,
    /// Holds each k-means row normalized: a cosine index's rows
    /// are of any norm, and a long one would pull its centroid
    /// harder than the rest (spherical k-means is of unit rows,
    /// Dhillon & Modha 2001). About a center, too, only their
    /// directions are near together.
    unit: bool,
    /// The first batch.
    sample: Sample,
    /// Places of the first batch whose rows a cosine index leaves
    /// out: zero vectors.
    left_out: HashSet<usize>,
    /// A row on its way to the spill.
    one: Option<Sample>,
    found: Vec<(Tid, Vec<f32>)>,
}

impl Sampler {
    /// `places` as `draw_sample` returns them: the sample's row
    /// `p` is the live row at ordinal `places[p]`. The sample is
    /// held as `empty` is, normalized if `unit`, a first batch of
    /// as many of `places` as `fit` holds so; the places past it
    /// are spilled ([`offer`](Self::offer)).
    #[cfg(test)]
    pub(crate) fn new(
        places: Vec<usize>,
        queries: Vec<u32>,
        fit: Fit,
        empty: Sample,
        unit: bool,
    ) -> Sampler {
        Self::try_new(places, queries, fit, empty, unit)
            .expect("pg_cubelet: no memory for the sample")
    }

    /// [`new`](Self::new), `None` where the memory for the first
    /// batch is not to be had.
    pub(crate) fn try_new(
        places: Vec<usize>,
        queries: Vec<u32>,
        fit: Fit,
        mut empty: Sample,
        unit: bool,
    ) -> Option<Sampler> {
        let mut train: Vec<(usize, usize)> = places
            .iter()
            .enumerate()
            .map(|(place, &ordinal)| (ordinal, place))
            .collect();
        train.sort_unstable();
        // A repeat would stall the walk past every later draw.
        assert!(
            train.windows(2).all(|w| w[0].0 < w[1].0)
                && queries.windows(2).all(|w| w[0] < w[1]),
            "pg_cubelet: sample ordinals not distinct"
        );
        // internal: the build makes `empty` by its fit.
        assert!(
            empty.rows() == 0
                && (empty.held() == fit.native()
                    || empty.held() == Held::FP8E3M4 && fit.rounds()),
            "pg_cubelet: a sampler of another holding"
        );
        let first = fit.rows(empty.held()).min(places.len());
        if !empty.try_resize(first) {
            return None;
        }

        Some(Sampler {
            train,
            next_train: 0,
            places,
            queries,
            next_query: 0,
            spares: Vec::new(),
            next_spare: 0,
            found_spares: Vec::new(),
            queries_left_out: 0,
            seen: 0,
            unit,
            sample: empty,
            left_out: HashSet::new(),
            one: None,
            found: Vec::new(),
        })
    }

    /// With spare query rows of `rows` live ones, drawn by `seed`:
    /// they stand in, in a random order, for the query rows a cosine
    /// index leaves out. Four each: at four zero vectors in five, a
    /// sample is still about full. None for another index.
    pub(crate) fn with_spares(
        mut self,
        rows: usize,
        seed: u64,
    ) -> Sampler {
        if !self.unit {
            return self;
        }
        let mut rng = SplitMix64::for_domain(seed, domain::SPARES);
        let mut spares = rng.distinct(rows, 4 * self.queries.len());
        spares.retain(|row| self.queries.binary_search(row).is_err());
        rng.shuffle(&mut spares);
        self.spares = spares
            .into_iter()
            .enumerate()
            .map(|(rank, row)| (row, rank))
            .collect();
        self.spares.sort_unstable();

        self
    }

    /// The next live row: `read` (detoast and check) only if drawn.
    /// A k-means row past the first batch goes to `spill`. A zero
    /// vector is dropped where the index is cosine: it holds none,
    /// no list is to be made for them, and as a query one ties with
    /// every row.
    pub(crate) fn offer(
        &mut self,
        tid: Tid,
        read: impl FnOnce() -> Vec<f32>,
        spill: &mut impl SpillSink,
    ) {
        let at = self.seen;
        self.seen += 1;
        let place = self
            .train
            .get(self.next_train)
            .filter(|t| t.0 == at)
            .map(|t| t.1);
        if place.is_some() {
            self.next_train += 1;
        }
        let query = self
            .queries
            .get(self.next_query)
            .is_some_and(|&q| q as usize == at);
        let spare = self
            .spares
            .get(self.next_spare)
            .filter(|s| s.0 as usize == at)
            .map(|s| s.1);
        if place.is_none() && !query && spare.is_none() {
            return;
        }
        let mut vector = read();
        self.next_query += usize::from(query);
        self.next_spare += usize::from(spare.is_some());
        if self.unit && !Metric::Cosine.indexes(&vector) {
            // Not those past it, which can be millions: none of them
            // is put into the spill.
            let batch = self.sample.rows();
            self.left_out.extend(place.filter(|&p| p < batch));
            self.queries_left_out += usize::from(query);

            return;
        }
        if let Some(rank) = spare {
            self.found_spares.push((rank, (tid, vector.clone())));
        }
        if query {
            self.found.push((tid, vector.clone()));
        }

        if let Some(place) = place {
            if self.unit {
                distance::normalize(&mut vector);
            }
            self.keep(place, &vector, spill);
        }
    }

    /// Row `place`: into the first batch, or past it to `spill`.
    fn keep(
        &mut self,
        place: usize,
        vector: &[f32],
        spill: &mut impl SpillSink,
    ) {
        if place < self.sample.rows() {
            self.sample.set(place, vector);

            return;
        }
        let one = self.one.get_or_insert_with(|| self.sample.like(1));
        one.set(0, vector);
        spill.put(place, one);
    }

    /// Once every row is offered: the first batch, less places past
    /// the rows seen (a concurrent build's table lost rows since
    /// the count) and those left out, and the query rows.
    pub(crate) fn finish(mut self) -> Filled {
        let mut sample = self.sample;
        sample.retain(|place| {
            self.places[place] < self.seen
                && !self.left_out.contains(&place)
        });

        self.found_spares.sort_unstable_by_key(|spare| spare.0);
        self.found.extend(
            self.found_spares
                .into_iter()
                .take(self.queries_left_out)
                .map(|spare| spare.1),
        );

        (sample, self.found)
    }
}

#[cfg(test)]
mod tests {
    use super::super::kmeans::Sample as _;
    use super::*;

    #[test]
    fn runs_merge_adjacent_blocks() {
        assert_eq!(
            runs(&[0, 1, 2, 5, 7, 8]),
            [(0, 3), (5, 1), (7, 2)]
        );
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn drawn_blocks_are_distinct_ascending_and_seeded() {
        let a = draw_blocks(1_000, 100, 7);
        assert_eq!(a.len(), 100);
        assert!(a.is_sorted() && a.windows(2).all(|w| w[0] < w[1]));
        assert!(a.iter().all(|&b| b < 1_000));
        assert_eq!(a, draw_blocks(1_000, 100, 7));
        assert_ne!(a, draw_blocks(1_000, 100, 8));
        assert_eq!(draw_blocks(5, 100, 7), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_count_scales_up_from_the_blocks_read() {
        let mut c = Count::default();
        for i in 0..30 {
            c.add(i % 3 != 0);
        }
        assert_eq!(c.table(10, 100), (300, 200));
        assert_eq!(c.table(100, 100), (30, 20));
        assert_eq!(c.table(120, 100), (30, 20));
    }

    /// No row is spilled: the first batch holds every place.
    struct NoSpill;

    impl SpillSink for NoSpill {
        fn put(
            &mut self,
            place: usize,
            _: &Sample,
        ) {
            panic!("place {place} spilled");
        }
    }

    /// The rows spilled, of two dimensions, each with its place.
    struct Spilled {
        held: Held,
        rows: Vec<(usize, Vec<f32>)>,
    }

    impl SpillSink for Spilled {
        fn put(
            &mut self,
            place: usize,
            row: &Sample,
        ) {
            assert_eq!(row.held(), self.held);
            let mut buf = [0f32; 2];
            self.rows.push((place, row.row(0, &mut buf).to_vec()));
        }
    }

    /// `rows` rows as `held`, E3M4 no option.
    fn own(
        held: Held,
        rows: usize,
    ) -> Fit {
        Fit::new(held, rows, None)
    }

    /// An empty sample of `f32` rows of `dim`.
    fn f32s(dim: usize) -> Sample {
        Sample::zeroed(Held::FP32, dim, 0)
    }

    /// A first batch the memory refuses makes no sampler.
    #[test]
    fn a_sampler_the_memory_refuses_is_not_made() {
        let make = || {
            Sampler::try_new(
                vec![4, 1, 9],
                vec![1, 6],
                own(Held::FP32, 3),
                f32s(1),
                false,
            )
        };
        crate::engine::rows::REFUSE_RESIZE.set(true);
        let refused = make();
        crate::engine::rows::REFUSE_RESIZE.set(false);
        assert!(refused.is_none());
        assert!(make().is_some());
    }

    #[test]
    fn the_sampler_takes_the_drawn_rows_in_sample_order() {
        // Place 0 is ordinal 4, place 1 ordinal 1, place 2 ordinal 9.
        let mut s = Sampler::new(
            vec![4, 1, 9],
            vec![1, 6],
            own(Held::FP32, 3),
            f32s(1),
            false,
        );
        let mut reads = Vec::new();
        for ordinal in 0..8u32 {
            s.offer(
                (ordinal, 1),
                || {
                    reads.push(ordinal);
                    vec![ordinal as f32]
                },
                &mut NoSpill,
            );
        }
        assert_eq!(reads, [1, 4, 6]);
        let (sample, found) = s.finish();
        // Ordinal 9 was never seen: its place is dropped.
        assert_eq!(sample.len(), 2);
        let mut buf = [0f32];
        assert_eq!(sample.row(0, &mut buf), [4.0]);
        assert_eq!(sample.row(1, &mut buf), [1.0]);
        let tids: Vec<Tid> = found.iter().map(|f| f.0).collect();
        assert_eq!(tids, [(1, 1), (6, 1)]);
    }

    /// A cosine index holds no zero vector: none is trained on or
    /// queried with, and none takes a place of the first batch.
    #[test]
    fn a_unit_sampler_leaves_zero_vectors_out() {
        for (unit, kept) in [(true, 2), (false, 4)] {
            let mut s = Sampler::new(
                vec![2, 0, 3, 1],
                vec![1, 2],
                own(Held::FP32, 4),
                f32s(2),
                unit,
            );
            for ordinal in 0..4u32 {
                let x = (ordinal % 2) as f32;
                s.offer((ordinal, 1), || vec![x, 0.0], &mut NoSpill);
            }
            let (sample, found) = s.finish();
            assert_eq!(sample.len(), kept);
            assert_eq!(found.len(), kept / 2);
        }
    }

    /// Of a table four fifths zero vectors, the queries left out
    /// have spares in their place; where none is left out, none
    /// stands in.
    #[test]
    fn spare_rows_stand_in_for_the_queries_left_out() {
        for zeros in [false, true] {
            let queries = (0..1_000).step_by(20).collect();
            let mut s = Sampler::new(
                vec![0],
                queries,
                own(Held::FP32, 1),
                f32s(2),
                true,
            )
            .with_spares(1_000, 7);
            for ordinal in 0..1_000u32 {
                // 10 of the 50 queries are no zero vector.
                let zero = zeros && ordinal / 20 % 5 != 0;
                let x = if zero {
                    0.0
                } else {
                    1.0
                };
                s.offer((ordinal, 1), || vec![x, 0.0], &mut NoSpill);
            }
            let (_, found) = s.finish();
            let mut tids: Vec<u32> =
                found.iter().map(|f| f.0.0).collect();
            assert!(found.iter().all(|f| f.1[0] == 1.0));
            if zeros {
                assert!((45..=50).contains(&tids.len()), "{tids:?}");
                tids.sort_unstable();
                tids.dedup();
                assert_eq!(tids.len(), found.len(), "a row twice");
            } else {
                assert!(tids.into_iter().eq((0..1_000).step_by(20)));
            }
        }
    }

    #[test]
    #[should_panic(expected = "not distinct")]
    fn a_repeated_ordinal_is_refused() {
        Sampler::new(
            vec![3, 3],
            Vec::new(),
            own(Held::FP32, 2),
            f32s(1),
            false,
        );
    }

    /// A row about a large offset: a step of its own E3M4 is 4.
    fn offset(ordinal: usize) -> Vec<f32> {
        let off = 0.01 * ordinal as f32;

        vec![100.0 + off, 100.0 - 2.0 * off]
    }

    /// A sample of more places than a batch holds: the first batch
    /// is kept, every later place spilled with its row, held as the
    /// batch is; of a table that lost rows since the count, the
    /// places past the rows seen are dropped. As E3M4 about a
    /// center, rows about an offset keep their spread.
    #[test]
    fn places_past_the_first_batch_are_spilled() {
        let (many, own, e3m4) = (300, 40, 100);
        let center: Arc<[f32]> = vec![101.5, 97.0].into();
        for (empty, batch) in [
            (Sample::about(center, 0), e3m4),
            (Sample::zeroed(Held::FP32, 2, 0), own),
            (Sample::zeroed(Held::FP16, 2, 0), own),
        ] {
            let held = empty.held();
            let fit = Fit::new(held, own, Some(e3m4));
            for offered in [many, 50] {
                // Place `p` is ordinal `many - 1 - p`.
                let places = (0..many).rev().collect();
                let mut s = Sampler::new(
                    places,
                    Vec::new(),
                    fit,
                    empty.like(0),
                    false,
                );
                let mut spilled = Spilled {
                    held,
                    rows: Vec::new(),
                };
                let mut reads = 0;
                for ordinal in 0..offered {
                    s.offer(
                        (ordinal as u32, 1),
                        || {
                            reads += 1;
                            offset(ordinal)
                        },
                        &mut spilled,
                    );
                }
                let (sample, _) = s.finish();
                assert_eq!(reads, offered);
                // The last `offered` places were seen.
                let seen = many - offered..many;
                let kept =
                    seen.clone().filter(|&p| p < batch).count();
                assert_eq!(sample.len(), kept, "{held:?} {offered}");
                let mut places: Vec<usize> =
                    spilled.rows.iter().map(|s| s.0).collect();
                places.sort_unstable();
                let past: Vec<usize> =
                    seen.filter(|&p| p >= batch).collect();
                assert_eq!(places, past, "{held:?} {offered}");
                // Kept in place order, from the first seen.
                let mut buf = [0f32; 2];
                let rows: Vec<(usize, Vec<f32>)> = (0..sample.rows())
                    .map(|j| {
                        let row = sample.row(j, &mut buf).to_vec();

                        (many - offered + j, row)
                    })
                    .collect();
                // Half a step: E3M4's at 3 from the center, where
                // its own at 100 is 2; an FP16's at 100.
                for (place, got) in rows.iter().chain(&spilled.rows) {
                    let want = offset(many - 1 - place);
                    assert!(
                        (got[0] - want[0]).abs() <= 0.07
                            && (got[1] - want[1]).abs() <= 0.07,
                        "{held:?} {place}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    /// A table that lost every row since the count: nothing left.
    #[test]
    fn a_sampler_past_every_row_keeps_none() {
        let mut s = Sampler::new(
            vec![4, 9],
            vec![7],
            own(Held::FP32, 2),
            f32s(1),
            false,
        );
        for ordinal in 0..3u32 {
            s.offer(
                (ordinal, 1),
                || unreachable!("not drawn"),
                &mut NoSpill,
            );
        }
        let (sample, found) = s.finish();
        assert_eq!(sample.len(), 0);
        assert!(found.is_empty());
    }

    /// Up to [`CENTER_ROWS`] every row is kept, and the center is
    /// their median; none, the origin.
    #[test]
    fn a_reservoir_keeps_its_first_rows() {
        let mut r = Reservoir::new(1, 2, false);
        assert_eq!(&*r.center(), [0.0, 0.0]);
        for i in 0..CENTER_ROWS {
            r.offer(|| vec![i as f32, 1e6]);
        }
        let median = (CENTER_ROWS - 1) as f32 / 2.0;
        assert_eq!(&*r.center(), [median, 1e6]);
    }

    /// A few huge rows leave the center among the rest, and rows
    /// of `f32::MAX` leave it finite.
    #[test]
    fn a_center_stays_among_most_rows() {
        let mut r = Reservoir::new(1, 1, false);
        for x in [3.0, 1e30, 1.0, 2.0, f32::MAX] {
            r.offer(|| vec![x]);
        }
        assert_eq!(&*r.center(), [3.0]);
        let mut r = Reservoir::new(1, 1, false);
        r.offer(|| vec![f32::MAX]);
        assert_eq!(&*r.center(), [f32::MAX]);
        r.offer(|| vec![f32::MAX]);
        assert_eq!(&*r.center(), [f32::MAX]);
    }

    /// Of unit rows, the center is of their directions and the
    /// sample holds them so, the query rows as they are.
    #[test]
    fn unit_rows_are_kept_normalized() {
        let mut r = Reservoir::new(1, 2, true);
        r.offer(|| vec![3e4, 4e4]);
        let near = |a: &[f32], b: [f32; 2]| {
            a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6)
        };
        assert!(near(&r.center(), [0.6, 0.8]));
        let mut s = Sampler::new(
            vec![0],
            vec![0],
            own(Held::FP32, 1),
            f32s(2),
            true,
        );
        s.offer((0, 1), || vec![3e-4, 4e-4], &mut NoSpill);
        let (sample, found) = s.finish();
        let mut buf = [0f32; 2];
        assert!(near(sample.row(0, &mut buf), [0.6, 0.8]));
        assert_eq!(found[0].1, [3e-4, 4e-4]);
    }

    /// An `f32` column's sample is held as `f32`s or as E3M4, never
    /// as FP16s.
    #[test]
    #[should_panic(expected = "another holding")]
    fn a_sampler_refuses_another_holding() {
        Sampler::new(
            vec![0],
            Vec::new(),
            Fit::new(Held::FP32, 1, Some(1)),
            Sample::zeroed(Held::FP16, 32, 0),
            false,
        );
    }

    /// A row of another length than the reservoir's is refused,
    /// while it fills and after.
    #[test]
    fn a_reservoir_refuses_a_row_of_another_length() {
        for (before, len) in [(0, 3), (0, 1), (CENTER_ROWS, 3)] {
            let caught = std::panic::catch_unwind(|| {
                let mut r = Reservoir::new(1, 2, false);
                for _ in 0..before {
                    r.offer(|| vec![0.0; 2]);
                }
                // Past the fill, a row is read only if kept: offer
                // until one is.
                for _ in 0..100 * CENTER_ROWS {
                    r.offer(|| vec![0.0; len]);
                }
            })
            .expect_err("a row of another length");
            let said = caught
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(
                said.contains("a row's length"),
                "{before} rows, then {len}: {said}"
            );
        }
    }

    /// The rows seed 7 keeps of 1,024, slot by slot, pinned: a draw
    /// moved or bounded otherwise keeps others.
    #[test]
    fn a_reservoir_keeps_the_rows_its_seed_kept() {
        let mut r = Reservoir::new(7, 1, false);
        for i in 0..1_024 {
            r.offer(|| vec![i as f32]);
        }
        let kept: Vec<u64> =
            r.rows.iter().map(|row| row[0] as u64).collect();
        assert_eq!(kept[..6], [580, 636, 425, 976, 885, 782]);
        let hash = kept
            .iter()
            .fold(0u64, |h, &i| h.wrapping_mul(31).wrapping_add(i));
        assert_eq!(hash, 9_465_189_974_908_235_020);
    }

    /// Past [`CENTER_ROWS`], each row is as likely to be kept (each
    /// of 1,024 a quarter of the time, over 400 seeds), and a row
    /// is read only to be kept: `256 x ln(4)` more of them, about.
    #[test]
    fn a_reservoir_keeps_each_row_as_likely() {
        let (rows, seeds) = (1_024, 400);
        let mut kept = vec![0u32; rows];
        let mut reads = 0;
        for seed in 0..seeds {
            let mut r = Reservoir::new(seed, 1, false);
            for i in 0..rows {
                r.offer(|| {
                    reads += 1;
                    vec![i as f32]
                });
            }
            assert_eq!(r.rows.len(), CENTER_ROWS, "seed {seed}");
            for row in &r.rows {
                kept[row[0] as usize] += 1;
            }
        }
        // 100 each: 5 standard deviations either way.
        assert!(
            kept.iter().all(|&k| (57..=143).contains(&k)),
            "{kept:?}"
        );
        let per = reads as f64 / seeds as f64 - CENTER_ROWS as f64;
        let want = CENTER_ROWS as f64 * 4f64.ln();
        assert!((per - want).abs() < 0.1 * want, "{per}");
        // The same seed keeps the same rows.
        let keep = |seed| {
            let mut r = Reservoir::new(seed, 1, false);
            (0..rows).for_each(|i| r.offer(|| vec![i as f32]));

            r.rows
        };
        assert_eq!(keep(7), keep(7));
        assert_ne!(keep(7), keep(8));
    }

    /// A full batch holds what it is charged.
    #[test]
    fn a_held_batch_takes_no_more_than_its_rows() {
        let row = BatchRow {
            tid: (0, 1),
            fval: 0,
            fnull: false,
            alive: true,
        };
        let mut held = HeldRows::new(3, 100, u64::MAX);
        for _ in 0..100 {
            assert_eq!(held.push(row, &[1.0; 3]), Push::Held);
        }
        let batch = &held.batches()[0];
        assert_eq!(batch.vectors.capacity(), 300);
        assert_eq!(batch.rows.capacity(), 100);
    }

    #[test]
    fn held_rows_stop_past_their_limit() {
        let row = BatchRow {
            tid: (0, 1),
            fval: 0,
            fnull: false,
            alive: true,
        };
        let per = Batch::row_bytes(2);
        let mut held = HeldRows::new(2, 2, 3 * per);
        for _ in 0..3 {
            assert_eq!(held.push(row, &[1.0, 2.0]), Push::Held);
        }
        assert_eq!(held.batches().len(), 2);
        assert_eq!(held.push(row, &[1.0, 2.0]), Push::OverLimit);
        assert_eq!(held.bytes(), 3 * per);
    }

    /// A size that overflows, and one no system has.
    #[test]
    fn a_batch_no_memory_holds_is_none() {
        assert!(Batch::try_with_capacity(2, usize::MAX).is_none());
        assert!(
            Batch::try_with_capacity(4, usize::MAX / 64).is_none()
        );
        assert!(Batch::try_with_capacity(4, 10).is_some());
    }

    /// Within its limit: the memory is what stops it.
    #[test]
    fn held_rows_say_when_the_memory_is_refused() {
        let row = BatchRow {
            tid: (0, 1),
            fval: 0,
            fnull: false,
            alive: true,
        };
        let mut held = HeldRows::new(4, usize::MAX / 64, u64::MAX);
        assert_eq!(held.push(row, &[1.0; 4]), Push::NoMemory);
        assert_eq!(held.bytes(), 0);
        assert!(held.batches().is_empty());
    }
}
