//! Where the build's rows come from between its passes: the blocks
//! its count reads, the batches its scan encodes, the rows it holds
//! when the table fits, and the samples it takes by place among the
//! live rows.

#![forbid(unsafe_code)]

use super::calibrate::Tid;
use super::rng::{SplitMix64, domain};
use super::rows::{Fit, Held, Sample, rounds_within_spread};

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

/// K-means rows a sampler reads before it settles how the sample is
/// held.
const PROBE_ROWS: usize = 64;

/// The k-means sample as it fills.
enum Filling {
    /// The first rows drawn, with their places, until
    /// [`PROBE_ROWS`] of them (or the pass's end) say how the sample
    /// is held ([`settle`]).
    Probing(Vec<(usize, Vec<f32>)>),
    Settled(Sample),
}

/// The sample that `rows` settle, with them set: every one of
/// `places` rows as FP8E3M4 if that rounds `rows` little against
/// their spread ([`rounds_within_spread`]), whatever the memory;
/// else the first `fit.own` of them as the column's own values.
fn settle(
    fit: Fit,
    rows: &[(usize, Vec<f32>)],
    dim: usize,
    places: usize,
) -> Sample {
    let vectors: Vec<&[f32]> =
        rows.iter().map(|r| r.1.as_slice()).collect();
    let mut sample = if rounds_within_spread(&vectors, dim) {
        Sample::zeroed(Held::FP8E3M4, dim, places)
    } else {
        Sample::zeroed(fit.native, dim, fit.own.min(places))
    };
    for (place, vector) in rows {
        if *place < sample.rows() {
            sample.set(*place, vector);
        }
    }

    sample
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
    dim: usize,
    fit: Fit,
    sample: Filling,
    found: Vec<(Tid, Vec<f32>)>,
}

impl Sampler {
    /// `places` as `draw_sample` returns them, [`Fit::most`] of
    /// them: the sample's row `p` is the live row at ordinal
    /// `places[p]`. The first rows settle whether the sample is
    /// every place as FP8E3M4 or the first `fit.own` as the column's
    /// own values (any of the draw's first places are as random).
    pub(crate) fn new(
        places: Vec<usize>,
        queries: Vec<u32>,
        fit: Fit,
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
        let sampler = Sampler {
            train,
            next_train: 0,
            dim,
            fit,
            sample: Filling::Probing(Vec::new()),
            places,
            queries,
            next_query: 0,
            seen: 0,
            found: Vec::new(),
        };

        if fit.e3m4.is_some() {
            sampler
        } else {
            sampler.unprobed()
        }
    }

    /// The sample as the column's own values, whatever its rows:
    /// where E3M4 is no smaller, and for a test.
    pub(crate) fn unprobed(mut self) -> Sampler {
        if let Filling::Probing(rows) = &self.sample {
            // Before any row is offered.
            assert!(rows.is_empty(), "pg_cubelet: rows probed");
            self.sample = Filling::Settled(Sample::zeroed(
                self.fit.native,
                self.dim,
                self.fit.own.min(self.places.len()),
            ));
        }

        self
    }

    /// Places the sample holds: every one until it is settled.
    fn held_places(&self) -> usize {
        match &self.sample {
            Filling::Probing(_) => self.places.len(),
            Filling::Settled(sample) => sample.rows(),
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
        let drawn = self
            .train
            .get(self.next_train)
            .filter(|t| t.0 == at)
            .map(|t| t.1);
        if drawn.is_some() {
            self.next_train += 1;
        }
        // A place past a sample settled smaller is not held.
        let place = drawn.filter(|&p| p < self.held_places());
        let query = self
            .queries
            .get(self.next_query)
            .is_some_and(|&q| q as usize == at);
        if place.is_none() && !query {
            return;
        }
        let vector = read();
        if let Some(place) = place {
            self.set(place, &vector);
        }

        if query {
            self.found.push((tid, vector));
            self.next_query += 1;
        }
    }

    /// Row `place` of the sample, or of the rows that settle it.
    fn set(
        &mut self,
        place: usize,
        vector: &[f32],
    ) {
        match &mut self.sample {
            Filling::Settled(sample) => sample.set(place, vector),
            Filling::Probing(rows) => {
                rows.push((place, vector.to_vec()));
                if rows.len() == PROBE_ROWS {
                    let sample = settle(
                        self.fit,
                        rows,
                        self.dim,
                        self.places.len(),
                    );
                    self.sample = Filling::Settled(sample);
                }
            }
        }
    }

    /// The sample, less places past the rows seen (a concurrent
    /// build's table lost rows since the count), and the query rows.
    pub(crate) fn finish(self) -> (Sample, Vec<(Tid, Vec<f32>)>) {
        let places = &self.places;
        let mut sample = match self.sample {
            Filling::Settled(sample) => sample,
            Filling::Probing(rows) => {
                settle(self.fit, &rows, self.dim, places.len())
            }
        };
        let seen = self.seen;
        sample.retain(|place| places[place] < seen);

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

    /// `rows` rows as `held`, E3M4 no smaller: never probed.
    fn own(
        held: Held,
        rows: usize,
    ) -> Fit {
        Fit {
            native: held,
            own: rows,
            e3m4: None,
        }
    }

    #[test]
    fn the_sampler_takes_the_drawn_rows_in_sample_order() {
        // Place 0 is ordinal 4, place 1 ordinal 1, place 2 ordinal 9.
        let mut s = Sampler::new(
            vec![4, 1, 9],
            vec![1, 6],
            own(Held::FP32, 3),
            1,
        );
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
        Sampler::new(vec![3, 3], Vec::new(), own(Held::FP32, 2), 1);
    }

    /// A row spread wide against E3M4's rounding: a direction of its
    /// own.
    fn wide(ordinal: usize) -> Vec<f32> {
        let turn = 0.7 * ordinal as f32;

        vec![turn.cos(), turn.sin()]
    }

    /// A row about a large offset: a step of E3M4 is 4 there.
    fn offset(ordinal: usize) -> Vec<f32> {
        let off = 0.01 * ordinal as f32;

        vec![100.0 + off, 100.0 - 2.0 * off]
    }

    /// The sample of a sampler of `rows` places, `own` of which fit
    /// as `held`, the first `first` rows made by `a`, the rest by
    /// `b`; and the rows it read.
    fn sampled(
        held: Held,
        (rows, own): (usize, usize),
        first: usize,
        a: fn(usize) -> Vec<f32>,
        b: fn(usize) -> Vec<f32>,
    ) -> (Sample, usize) {
        let fit = Fit {
            native: held,
            own,
            e3m4: Some(rows),
        };
        // Place `p` is ordinal `rows - 1 - p`.
        let places = (0..rows).rev().collect();
        let mut s = Sampler::new(places, Vec::new(), fit, 2);
        let mut reads = 0;
        for ordinal in 0..rows {
            s.offer((ordinal as u32, 1), || {
                reads += 1;
                if ordinal < first {
                    a(ordinal)
                } else {
                    b(ordinal)
                }
            });
        }

        (s.finish().0, reads)
    }

    /// Rows E3M4 rounds little against their spread are held as
    /// FP8E3M4 with memory to spare; rows about an offset as the
    /// column's own values. The first [`PROBE_ROWS`] decide.
    #[test]
    fn the_first_rows_settle_how_the_sample_is_held() {
        let many = 3 * PROBE_ROWS;
        let held_after = |held, rows, first, a, b| {
            let (sample, reads) =
                sampled(held, (rows, rows), first, a, b);
            assert_eq!((sample.len(), reads), (rows, rows));

            sample.held()
        };
        for held in [Held::FP32, Held::FP16] {
            for rows in [many, 5] {
                assert_eq!(
                    held_after(held, rows, rows, wide, wide),
                    Held::FP8E3M4
                );
                assert_eq!(
                    held_after(held, rows, rows, offset, offset),
                    held
                );
            }
            assert_eq!(
                held_after(held, many, PROBE_ROWS, wide, offset),
                Held::FP8E3M4
            );
            assert_eq!(
                held_after(held, many, PROBE_ROWS, offset, wide),
                held
            );
        }
    }

    /// Where the column's own values do not all fit: rows E3M4
    /// rounds little fill every place as FP8E3M4; rows about an
    /// offset fill the first places that fit as their own values,
    /// and the rest are no longer read.
    #[test]
    fn a_sample_e3m4_would_round_away_shrinks_instead() {
        let (many, fits) = (4 * PROBE_ROWS, PROBE_ROWS + 9);
        for held in [Held::FP32, Held::FP16] {
            let (sample, reads) =
                sampled(held, (many, fits), many, wide, wide);
            assert_eq!(sample.held(), Held::FP8E3M4);
            assert_eq!((sample.len(), reads), (many, many));

            let (sample, reads) =
                sampled(held, (many, fits), many, offset, offset);
            assert_eq!(sample.held(), held);
            assert_eq!(sample.len(), fits);
            // The probe's rows, then only those of the places held:
            // the last `fits` ordinals.
            assert_eq!(reads, PROBE_ROWS + fits);
            let mut buf = [0f32; 2];
            for place in [0, fits - 1] {
                let ordinal = many - 1 - place;
                let want = offset(ordinal);
                let got = sample.row(place, &mut buf);
                assert!(
                    (got[0] - want[0]).abs() <= 0.05,
                    "{place}: {got:?} against {want:?}"
                );
            }
            // Fewer rows than the probe: settled at the end.
            let (sample, _) =
                sampled(held, (9, 4), 9, offset, offset);
            assert_eq!((sample.held(), sample.len()), (held, 4));
        }
    }

    /// A table that lost every row since the count: nothing left.
    #[test]
    fn a_sampler_past_every_row_keeps_none() {
        let mut s =
            Sampler::new(vec![4, 9], vec![7], own(Held::FP32, 2), 1);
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
