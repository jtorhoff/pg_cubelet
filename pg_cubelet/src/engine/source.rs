//! Where the build's rows come from between its passes: the blocks
//! its count reads, the batches its scan encodes, the rows it holds
//! when the table fits, and the samples it takes by place among the
//! live rows.

#![forbid(unsafe_code)]

use super::calibrate::Tid;
use super::rng::{SplitMix64, domain};
use super::rows::{Fit, Held, Rounding, Sample};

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

/// K-means rows a sampler reads before it settles how the sample is
/// held.
const PROBE_ROWS: usize = 64;

/// Where a [`Sampler`] puts a sample row past the first batch:
/// its place, and the row as a one-row sample held as the batch is.
pub(crate) type Spill<'a> = &'a mut dyn FnMut(usize, &Sample);

/// The k-means sample's first batch as it fills.
enum Filling {
    /// The first rows drawn, with their places, until
    /// [`PROBE_ROWS`] of them (or the pass's end) say how the sample
    /// is held ([`settle`]).
    Probing(Vec<(usize, Vec<f32>)>),
    Settled(Sample),
}

/// The first batch held as `held`, for as many of `places` as
/// fit: the later batches are as large ([`Fit::rows`]).
fn first_batch(
    fit: Fit,
    held: Held,
    dim: usize,
    places: usize,
) -> Sample {
    Sample::zeroed(held, dim, fit.rows(held).min(places))
}

/// The batch that `rows` settle, empty: the first `fit.most()` of
/// `places` rows as FP8E3M4 if that rounds `rows`, added to
/// `rounding`, little against their spread; else the first
/// `fit.own()` of them as the column's own values.
fn settle(
    fit: Fit,
    rows: &[(usize, Vec<f32>)],
    rounding: &mut Rounding,
    dim: usize,
    places: usize,
) -> Sample {
    rows.iter().for_each(|row| rounding.add(&row.1));

    let held = if rounding.within_spread() {
        Held::FP8E3M4
    } else {
        fit.native()
    };

    first_batch(fit, held, dim, places)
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
    /// Live rows offered so far.
    seen: usize,
    dim: usize,
    fit: Fit,
    sample: Filling,
    /// A row on its way to the spill.
    one: Option<Sample>,
    /// Of every row of a sample held as FP8E3M4, and of the rows
    /// that settled it.
    rounding: Rounding,
    found: Vec<(Tid, Vec<f32>)>,
}

impl Sampler {
    /// `places` as `draw_sample` returns them: the sample's row
    /// `p` is the live row at ordinal `places[p]`. The first rows
    /// offered settle whether the sample is held as FP8E3M4, a
    /// batch of `fit.most()` rows, or as the column's own values,
    /// one of `fit.own()` (any of the draw's first places are as
    /// random). They are the table's first, not any rows: the whole
    /// sample is weighed once filled ([`finish`]). The first batch
    /// is kept, the places past it spilled ([`offer`]).
    ///
    /// [`offer`]: Self::offer
    /// [`finish`]: Self::finish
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
            one: None,
            rounding: Rounding::new(dim),
            places,
            queries,
            next_query: 0,
            seen: 0,
            found: Vec::new(),
        };

        if fit.rounds() {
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
            self.sample = Filling::Settled(first_batch(
                self.fit,
                self.fit.native(),
                self.dim,
                self.places.len(),
            ));
        }

        self
    }

    /// The next live row: `read` (detoast and check) only if drawn.
    /// A k-means row past the first batch goes to `spill`.
    pub(crate) fn offer(
        &mut self,
        tid: Tid,
        read: impl FnOnce() -> Vec<f32>,
        spill: Spill,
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
        if place.is_none() && !query {
            return;
        }
        let vector = read();
        if let Some(place) = place {
            self.set(place, &vector, spill);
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
        spill: Spill,
    ) {
        match &mut self.sample {
            Filling::Settled(sample) => {
                if sample.held() == Held::FP8E3M4 {
                    self.rounding.add(vector);
                }
                self.keep(place, vector, spill);
            }
            Filling::Probing(rows) => {
                rows.push((place, vector.to_vec()));
                if rows.len() == PROBE_ROWS {
                    self.settle(spill);
                }
            }
        }
    }

    /// Row `place` of a settled sample: into the first batch, or
    /// past it to `spill`.
    fn keep(
        &mut self,
        place: usize,
        vector: &[f32],
        spill: Spill,
    ) {
        let Filling::Settled(sample) = &mut self.sample else {
            unreachable!("pg_cubelet: sample unsettled")
        };
        if place < sample.rows() {
            sample.set(place, vector);

            return;
        }
        let (held, dim) = (sample.held(), self.dim);
        let one = self
            .one
            .get_or_insert_with(|| Sample::zeroed(held, dim, 1));
        one.set(0, vector);
        spill(place, one);
    }

    /// Settles a sample still probing, on the rows it has.
    fn settle(
        &mut self,
        spill: Spill,
    ) {
        let Filling::Probing(rows) = &mut self.sample else {
            return;
        };
        let rows = std::mem::take(rows);
        let sample = settle(
            self.fit,
            &rows,
            &mut self.rounding,
            self.dim,
            self.places.len(),
        );
        self.sample = Filling::Settled(sample);
        for (place, vector) in &rows {
            self.keep(*place, vector, spill);
        }
    }

    /// Once every row is offered: the first batch, less places past
    /// the rows seen (a concurrent build's table lost rows since
    /// the count), and the query rows. `Err` where the sample is
    /// held as FP8E3M4 on its first rows' word and E3M4 rounds the
    /// whole of it away: a sampler of the same rows as the column's
    /// own values, to offer every row again, what was spilled
    /// thrown away. That one's is `Ok`.
    pub(crate) fn finish(
        mut self,
        spill: Spill,
    ) -> Result<Filled, Box<Sampler>> {
        self.settle(spill);
        let Filling::Settled(mut sample) = self.sample else {
            unreachable!("pg_cubelet: sample unsettled")
        };
        if sample.held() == Held::FP8E3M4
            && !self.rounding.within_spread()
        {
            // Freed first: the two samples need not fit together.
            drop((sample, self.found, self.train));
            let own = Sampler::new(
                self.places,
                self.queries,
                self.fit,
                self.dim,
            );

            return Err(Box::new(own.unprobed()));
        }
        let places = &self.places;
        let seen = self.seen;
        sample.retain(|place| places[place] < seen);

        Ok((sample, self.found))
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
    fn none(
        place: usize,
        _: &Sample,
    ) {
        panic!("place {place} spilled");
    }

    /// What a sampler E3M4 does not round away took.
    fn done(s: Sampler) -> Filled {
        s.finish(&mut none)
            .unwrap_or_else(|_| panic!("rounded away"))
    }

    /// `rows` rows as `held`, E3M4 no smaller: never probed.
    fn own(
        held: Held,
        rows: usize,
    ) -> Fit {
        Fit::new(held, rows, None)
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
            s.offer(
                (ordinal, 1),
                || {
                    reads.push(ordinal);
                    vec![ordinal as f32]
                },
                &mut none,
            );
        }
        assert_eq!(reads, [1, 4, 6]);
        let (sample, found) = done(s);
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

    /// The first batch of a sampler of `rows` places, `own` of
    /// which fit as `held` and `e3m4` as FP8E3M4, offered the first
    /// `offered` rows as a build does (again if E3M4 rounds them
    /// away): the first `first` made by `a`, the rest by `b`. And
    /// the rows it read, and the places it spilled, with their
    /// rows.
    fn sampled_in(
        held: Held,
        (rows, own, e3m4): (usize, usize, usize),
        offered: usize,
        first: usize,
        a: fn(usize) -> Vec<f32>,
        b: fn(usize) -> Vec<f32>,
    ) -> (Sample, usize, Vec<(usize, Vec<f32>)>) {
        let fit = Fit::new(held, own, Some(e3m4));
        // Place `p` is ordinal `rows - 1 - p`.
        let places = (0..rows).rev().collect();
        let mut s = Sampler::new(places, Vec::new(), fit, 2);
        let mut reads = 0;
        let mut spilled = Vec::new();
        let mut held_as = Vec::new();
        let mut spill = |place: usize, one: &Sample| {
            let mut buf = [0f32; 2];
            spilled.push((place, one.row(0, &mut buf).to_vec()));
            held_as.push(one.held());
        };
        let mut offer = |s: &mut Sampler, spill: Spill| {
            for ordinal in 0..offered {
                s.offer(
                    (ordinal as u32, 1),
                    || {
                        reads += 1;
                        if ordinal < first {
                            a(ordinal)
                        } else {
                            b(ordinal)
                        }
                    },
                    spill,
                );
            }
        };
        offer(&mut s, &mut spill);
        let sample = match s.finish(&mut spill) {
            Ok((sample, _)) => sample,
            Err(mut own) => {
                // As a build does: what was spilled is thrown away.
                let mut again = Vec::new();
                let mut spill = |place: usize, one: &Sample| {
                    let mut buf = [0f32; 2];
                    again
                        .push((place, one.row(0, &mut buf).to_vec()));
                    assert_eq!(one.held(), held);
                };
                offer(&mut own, &mut spill);
                let sample = own
                    .finish(&mut spill)
                    .unwrap_or_else(|_| panic!("rounded away"))
                    .0;

                return (sample, reads, again);
            }
        };
        assert!(held_as.iter().all(|&h| h == sample.held()));

        (sample, reads, spilled)
    }

    /// [`sampled_in`], every place fitting as FP8E3M4: only a
    /// sample held as the column's own values spills.
    fn sampled_of(
        held: Held,
        (rows, own): (usize, usize),
        offered: usize,
        first: usize,
        a: fn(usize) -> Vec<f32>,
        b: fn(usize) -> Vec<f32>,
    ) -> (Sample, usize) {
        let (sample, reads, spilled) =
            sampled_in(held, (rows, own, rows), offered, first, a, b);
        // The places past the batch, as their ordinals come.
        let past: Vec<usize> =
            (sample.rows()..rows.min(offered)).rev().collect();
        let places: Vec<usize> =
            spilled.iter().map(|s| s.0).collect();
        if sample.held() == Held::FP8E3M4 {
            assert!(places.is_empty());
        } else if offered == rows {
            assert_eq!(places, past);
        }

        (sample, reads)
    }

    /// [`sampled_of`], every row offered.
    fn sampled(
        held: Held,
        (rows, own): (usize, usize),
        first: usize,
        a: fn(usize) -> Vec<f32>,
        b: fn(usize) -> Vec<f32>,
    ) -> (Sample, usize) {
        sampled_of(held, (rows, own), rows, first, a, b)
    }

    /// Rows E3M4 rounds little against their spread are held as
    /// FP8E3M4 with memory to spare; rows about an offset as the
    /// column's own values. The first 64 decide, and the rows are
    /// read once.
    #[test]
    fn the_first_rows_settle_how_the_sample_is_held() {
        assert_eq!(PROBE_ROWS, 64);
        let many = 192;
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
                held_after(held, many, 64, offset, wide),
                held
            );
            // A few rows about an offset among many spread wide do
            // not round the whole away.
            assert_eq!(
                held_after(held, many, many - 2, wide, offset),
                Held::FP8E3M4
            );
        }
    }

    /// The table's first rows are not any rows: a sample they
    /// settled as FP8E3M4 that E3M4 rounds away as a whole is read
    /// again, as the column's own values. Here they are copies of
    /// a row E3M4 holds exactly, near the rest.
    #[test]
    fn a_sample_its_first_rows_misjudged_is_read_again() {
        let (many, fits) = (192, 80);
        let copy = |_| vec![96.0, 104.0];
        for held in [Held::FP32, Held::FP16] {
            for first in [64, 65, 100] {
                let (sample, reads) =
                    sampled(held, (many, fits), first, copy, offset);
                assert_eq!(sample.held(), held, "{first}");
                assert_eq!(sample.len(), fits, "{first}");
                // Every place, twice.
                assert_eq!(reads, 2 * many, "{first}");
                let mut buf = [0f32; 2];
                let got = sample.row(0, &mut buf);
                assert!(
                    (got[0] - offset(many - 1)[0]).abs() <= 0.05,
                    "{got:?}"
                );
            }
        }
    }

    /// A table that lost rows since the count, the sampler still
    /// probing at its end or settled before it: the places past the
    /// rows seen are dropped, the rest hold their rows.
    #[test]
    fn a_sample_keeps_the_rows_seen_however_far_it_got() {
        let many = 200;
        for offered in [20, 150] {
            let (sample, reads) = sampled_of(
                Held::FP32,
                (many, many),
                offered,
                offered,
                wide,
                wide,
            );
            assert_eq!(sample.held(), Held::FP8E3M4, "{offered}");
            assert_eq!((sample.len(), reads), (offered, offered));
            // Place `p` was ordinal `many - 1 - p`: the last places
            // were seen, in place order.
            let mut buf = [0f32; 2];
            for (row, ordinal) in [(0, offered - 1), (offered - 1, 0)]
            {
                let want = wide(ordinal);
                let got = sample.row(row, &mut buf);
                assert!(
                    (got[0] - want[0]).abs() <= 0.04
                        && (got[1] - want[1]).abs() <= 0.04,
                    "{offered}, {row}: {got:?} against {want:?}"
                );
            }
        }
    }

    /// Where the column's own values do not all fit: rows E3M4
    /// rounds little fill every place as FP8E3M4; rows about an
    /// offset fill the first places that fit as their own values,
    /// and the rest are spilled.
    #[test]
    fn a_sample_e3m4_would_round_away_spills_instead() {
        let (many, fits) = (256, 73);
        for held in [Held::FP32, Held::FP16] {
            let (sample, reads) =
                sampled(held, (many, fits), many, wide, wide);
            assert_eq!(sample.held(), Held::FP8E3M4);
            assert_eq!((sample.len(), reads), (many, many));

            let (sample, reads) =
                sampled(held, (many, fits), many, offset, offset);
            assert_eq!(sample.held(), held);
            assert_eq!(sample.len(), fits);
            assert_eq!(reads, many);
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

    /// A sample of more places than a batch holds either way: the
    /// first batch is kept, every later place spilled with its row,
    /// held as the batch is, whenever the sample settled.
    #[test]
    fn places_past_the_first_batch_are_spilled() {
        let (many, own, e3m4) = (300, 40, 100);
        for (held, row, batch) in [
            (Held::FP32, wide as fn(usize) -> Vec<f32>, e3m4),
            (Held::FP16, wide, e3m4),
            (Held::FP32, offset, own),
            (Held::FP16, offset, own),
        ] {
            // Fewer rows than the probe settle at the end.
            for offered in [many, 50] {
                let (sample, reads, spilled) = sampled_in(
                    held,
                    (many, own, e3m4),
                    offered,
                    offered,
                    row,
                    row,
                );
                assert_eq!(reads, offered);
                // Place `p` is ordinal `many - 1 - p`: the last
                // `offered` places were seen.
                let seen = many - offered..many;
                let kept =
                    seen.clone().filter(|&p| p < batch).count();
                assert_eq!(sample.len(), kept, "{held:?} {offered}");
                let mut places: Vec<usize> =
                    spilled.iter().map(|s| s.0).collect();
                places.sort_unstable();
                let past: Vec<usize> =
                    seen.filter(|&p| p >= batch).collect();
                assert_eq!(places, past, "{held:?} {offered}");
                for (place, got) in &spilled {
                    let want = row(many - 1 - place);
                    assert!(
                        (got[0] - want[0]).abs() <= 0.05
                            && (got[1] - want[1]).abs() <= 0.05,
                        "{place}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    /// A table that lost every row since the count: nothing left.
    #[test]
    fn a_sampler_past_every_row_keeps_none() {
        let mut s =
            Sampler::new(vec![4, 9], vec![7], own(Held::FP32, 2), 1);
        for ordinal in 0..3u32 {
            s.offer(
                (ordinal, 1),
                || unreachable!("not drawn"),
                &mut none,
            );
        }
        let (sample, found) = done(s);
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
