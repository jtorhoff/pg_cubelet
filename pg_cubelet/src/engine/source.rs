//! Where the build's rows come from between its passes: the blocks
//! its count reads, the batches its scan encodes, the rows it holds
//! when the table fits, and the samples it takes by place among the
//! live rows.

#![forbid(unsafe_code)]

use super::calibrate::Tid;
use super::rng::{SplitMix64, domain};
use super::rows::{Held, Sample};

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

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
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

    /// `false` once the rows pass the limit: drop them then.
    pub(crate) fn push(
        &mut self,
        row: BatchRow,
        vector: &[f32],
    ) -> bool {
        self.bytes += Batch::row_bytes(self.dim);
        if self.bytes > self.limit {
            return false;
        }
        match self.batches.last_mut() {
            Some(b) if b.len() < self.batch_rows => {
                b.push(row, vector)
            }
            _ => {
                let mut b =
                    Batch::with_capacity(self.dim, self.batch_rows);
                b.push(row, vector);
                self.batches.push(b);
            }
        }

        true
    }

    /// Bytes held.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn batches(&self) -> &[Batch] {
        &self.batches
    }
}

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
    /// Live rows offered so far.
    seen: usize,
    sample: Sample,
    found: Vec<(Tid, Vec<f32>)>,
}

impl Sampler {
    /// `places` as `draw_sample` returns them: the sample's row `p`
    /// is the live row at ordinal `places[p]`.
    pub(crate) fn new(
        places: Vec<usize>,
        queries: Vec<u32>,
        held: Held,
        dim: usize,
    ) -> Sampler {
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

        Sampler {
            train,
            next_train: 0,
            sample: Sample::zeroed(held, dim, places.len()),
            places,
            queries,
            next_query: 0,
            seen: 0,
            found: Vec::new(),
        }
    }

    /// The next live row: `read` (detoast and check) only if drawn.
    pub(crate) fn offer(
        &mut self,
        tid: Tid,
        read: impl FnOnce() -> Vec<f32>,
    ) {
        let at = self.seen;
        self.seen += 1;
        let place = self
            .train
            .get(self.next_train)
            .filter(|t| t.0 == at)
            .map(|t| t.1);
        let query = self
            .queries
            .get(self.next_query)
            .is_some_and(|&q| q as usize == at);
        if place.is_none() && !query {
            return;
        }
        let vector = read();
        if let Some(place) = place {
            self.sample.set(place, &vector);
            self.next_train += 1;
        }

        if query {
            self.found.push((tid, vector));
            self.next_query += 1;
        }
    }

    /// The sample, less places past the rows seen (a concurrent
    /// build's table lost rows since the count), and the query rows.
    pub(crate) fn finish(mut self) -> (Sample, Vec<(Tid, Vec<f32>)>) {
        let seen = self.seen;
        let places = &self.places;
        self.sample.retain(|place| places[place] < seen);

        (self.sample, self.found)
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

    #[test]
    fn the_sampler_takes_the_drawn_rows_in_sample_order() {
        // Place 0 is ordinal 4, place 1 ordinal 1, place 2 ordinal 9.
        let mut s =
            Sampler::new(vec![4, 1, 9], vec![1, 6], Held::FP32, 1);
        let mut reads = Vec::new();
        for ordinal in 0..8u32 {
            s.offer((ordinal, 1), || {
                reads.push(ordinal);
                vec![ordinal as f32]
            });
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

    #[test]
    #[should_panic(expected = "not distinct")]
    fn a_repeated_ordinal_is_refused() {
        Sampler::new(vec![3, 3], Vec::new(), Held::FP32, 1);
    }

    /// A table that lost every row since the count: nothing left.
    #[test]
    fn a_sampler_past_every_row_keeps_none() {
        let mut s = Sampler::new(vec![4, 9], vec![7], Held::FP32, 1);
        for ordinal in 0..3u32 {
            s.offer((ordinal, 1), || unreachable!("not drawn"));
        }
        let (sample, found) = s.finish();
        assert_eq!(sample.len(), 0);
        assert!(found.is_empty());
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
            assert!(held.push(row, &[1.0; 3]));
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
            assert!(held.push(row, &[1.0, 2.0]));
        }
        assert_eq!(held.batches().len(), 2);
        assert!(!held.push(row, &[1.0, 2.0]));
    }
}
