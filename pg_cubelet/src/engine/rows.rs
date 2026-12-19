//! A batch of the k-means sample, held as the column's own values:
//! a `vector`'s `f32`s or a `halfvec`'s halves ([`FP16`]). A sample
//! E3M4 rounds little against its spread ([`Rounding`], this
//! module's own rule, from no paper) is held as E3M4 bytes instead,
//! whatever the memory: a quarter of an `f32` row, so a batch is
//! more rows where a full one does not fit ([`Fit`]).

#![forbid(unsafe_code)]

use super::kmeans;
use crate::vector::E3M4;

/// A component held as itself: an IEEE 754 binary32, named beside
/// [`FP16`].
pub(crate) type FP32 = f32;

/// How the k-means sample holds one component: a row at a time,
/// into and out of `f32`s.
pub(crate) trait Component: Copy + Default {
    /// `xs` into `out`, which holds as many.
    fn from_f32s(
        xs: &[FP32],
        out: &mut [Self],
    );

    /// `held` into `out`, which holds as many.
    fn to_f32s(
        held: &[Self],
        out: &mut [FP32],
    );
}

impl Component for FP32 {
    fn from_f32s(
        xs: &[FP32],
        out: &mut [Self],
    ) {
        out.copy_from_slice(xs);
    }

    fn to_f32s(
        held: &[Self],
        out: &mut [FP32],
    ) {
        out.copy_from_slice(held);
    }
}

/// A `halfvec` component's binary16 bits, half an `f32`'s bytes. See
/// [`crate::vector::FP16`].
pub(crate) use crate::vector::FP16;

impl Component for FP16 {
    /// Exact: `xs` are a `halfvec`'s own values.
    fn from_f32s(
        xs: &[FP32],
        out: &mut [Self],
    ) {
        crate::vector::f32_to_halves(xs, out);
    }

    fn to_f32s(
        held: &[Self],
        out: &mut [FP32],
    ) {
        crate::vector::fp16s_to_f32(held, out);
    }
}

/// How the k-means sample holds a row's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    FP32,
    /// Halves: a `halfvec` column.
    FP16,
    /// An E3M4 byte a component, read times the row's own power of
    /// two (an `f32` a row), so a row of any scale keeps 4 mantissa
    /// bits: either column, rounded.
    FP8E3M4,
}

impl Held {
    /// The column's own values: a `halfvec`'s halves (`half`), a
    /// `vector`'s `f32`s.
    pub(crate) const fn native(half: bool) -> Held {
        if half {
            Held::FP16
        } else {
            Held::FP32
        }
    }

    /// Bytes a held row of `dim` components takes.
    pub(crate) const fn row_bytes(
        self,
        dim: usize,
    ) -> usize {
        match self {
            Held::FP32 => dim * size_of::<FP32>(),
            Held::FP16 => dim * size_of::<FP16>(),
            Held::FP8E3M4 => {
                dim * size_of::<E3M4>() + size_of::<f32>()
            }
        }
    }
}

/// The rows of a batch of a build's k-means sample that fit its
/// memory ([`kmeans::batch_size`]), as the column's own values and
/// as E3M4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fit {
    /// How the column's own values are held.
    native: Held,
    /// Rows that fit so.
    own: usize,
    /// Rows that fit as E3M4, as many or more; `None` where an E3M4
    /// row is no smaller (a `vector` of 1 dimension, a `halfvec` of
    /// 4 or fewer): never held so.
    e3m4: Option<usize>,
}

impl Fit {
    /// Of `live` rows of a `half` column, in `memory` bytes.
    pub(crate) fn of(
        half: bool,
        live: usize,
        n_lists: u32,
        dim: usize,
        memory: u64,
    ) -> Fit {
        let rows = |held: Held| {
            kmeans::batch_size(
                live,
                n_lists,
                dim,
                held.row_bytes(dim),
                memory,
            )
        };
        let native = Held::native(half);
        let smaller =
            Held::FP8E3M4.row_bytes(dim) < native.row_bytes(dim);

        Fit {
            native,
            own: rows(native),
            e3m4: smaller.then(|| rows(Held::FP8E3M4)),
        }
    }

    /// TEST-ONLY: of `own` rows as `native` and `e3m4` as E3M4.
    #[cfg(test)]
    pub(crate) fn new(
        native: Held,
        own: usize,
        e3m4: Option<usize>,
    ) -> Fit {
        assert!(e3m4.is_none_or(|rows| rows >= own));

        Fit { native, own, e3m4 }
    }

    /// How the column's own values are held.
    pub(crate) fn native(self) -> Held {
        self.native
    }

    /// Rows of a batch held as the column's own values.
    pub(crate) fn own(self) -> usize {
        self.own
    }

    /// Whether a batch may be held as E3M4.
    pub(crate) fn rounds(self) -> bool {
        self.e3m4.is_some()
    }

    /// Whether a batch held as E3M4 holds `rows` rows.
    pub(crate) fn holds_as_e3m4(
        self,
        rows: usize,
    ) -> bool {
        self.e3m4.is_some_and(|fits| rows <= fits)
    }

    /// With the E3M4 rows of `more`, a fit of the same rows in no
    /// less memory: as many or more.
    pub(crate) fn with_e3m4_of(
        self,
        more: Fit,
    ) -> Fit {
        assert!(
            more.e3m4 >= self.e3m4,
            "pg_cubelet: a fit of less memory"
        );

        Fit {
            e3m4: more.e3m4,
            ..self
        }
    }

    /// With at most `rows` rows a batch, either way.
    pub(crate) fn capped(
        self,
        rows: usize,
    ) -> Fit {
        Fit {
            own: self.own.min(rows),
            e3m4: self.e3m4.map(|fits| fits.min(rows)),
            ..self
        }
    }

    /// The most rows a batch holds either way.
    pub(crate) fn most(self) -> usize {
        self.e3m4.unwrap_or(self.own)
    }

    /// Rows of a batch held as `held`.
    pub(crate) fn rows(
        self,
        held: Held,
    ) -> usize {
        match held {
            Held::FP8E3M4 => self.most(),
            Held::FP32 | Held::FP16 => self.own,
        }
    }
}

/// The most of rows' squared distances from their mean that the
/// squares of E3M4's rounding may sum to, for a sample of such rows
/// to be held as E3M4: 1%, chosen by this module, not measured to be
/// the best.
const MAX_ROUNDING: f64 = 0.01;

/// What E3M4 moves rows by, weighed against their spread, a row at
/// a time. A row's rounding is relative to its largest component,
/// so rows apart by less (about a large common offset, or along one
/// dominant component) are rounded away.
pub(crate) struct Rounding {
    /// The first row: the sums are of the rows less it, which
    /// spreads them as much and cancels less about an offset.
    origin: Vec<f32>,
    /// Each component's sum over the rows.
    sums: Vec<f64>,
    /// The squares of the rows' components less the first row's,
    /// summed.
    squares: f64,
    /// The squares of what rounding moved the components by.
    moved: f64,
    rows: usize,
    codes: Vec<E3M4>,
    back: Vec<f32>,
}

impl Rounding {
    /// Of no rows yet, of `dim` components each.
    pub(crate) fn new(dim: usize) -> Rounding {
        Rounding {
            origin: Vec::new(),
            sums: vec![0.0; dim],
            squares: 0.0,
            moved: 0.0,
            rows: 0,
            codes: vec![E3M4::default(); dim],
            back: vec![0.0; dim],
        }
    }

    pub(crate) fn add(
        &mut self,
        row: &[f32],
    ) {
        if self.rows == 0 {
            self.origin = row.to_vec();
        }
        self.rows += 1;
        let by = E3M4::scale(row);
        E3M4::from_f32s(row, by, &mut self.codes);
        E3M4::to_f32s(&self.codes, by.recip(), &mut self.back);
        let from = self.origin.iter().zip(&mut self.sums);
        for ((&x, &y), (&o, sum)) in
            row.iter().zip(&self.back).zip(from)
        {
            let x = f64::from(x);
            let (off, moved) = (x - f64::from(o), x - f64::from(y));
            *sum += off;
            self.squares += off * off;
            self.moved += moved * moved;
        }
    }

    /// Whether E3M4 moves the rows little against their spread: by
    /// at most [`MAX_ROUNDING`] of their squared distances from
    /// their mean. No rows are not; rows E3M4 holds exactly are.
    pub(crate) fn within_spread(&self) -> bool {
        if self.rows == 0 {
            return false;
        }
        let n = self.rows as f64;
        let mean: f64 = self.sums.iter().map(|s| s * s / n).sum();
        let spread = (self.squares - mean).max(0.0);

        self.moved <= MAX_ROUNDING * spread
    }
}

/// A batch of the k-means sample, held as [`Held`] says: `dim`
/// components a row, filled by place ([`set`](Self::set)).
pub(crate) struct Sample {
    dim: usize,
    values: Values,
}

enum Values {
    FP32(Vec<FP32>),
    FP16(Vec<FP16>),
    /// `scales[row]` is what the row's codes are read times: the
    /// inverse of what they were encoded times ([`E3M4::scale`]).
    FP8E3M4 {
        codes: Vec<E3M4>,
        scales: Vec<f32>,
    },
}

impl Sample {
    /// `rows` rows of zeros, as `held`.
    pub(crate) fn zeroed(
        held: Held,
        dim: usize,
        rows: usize,
    ) -> Sample {
        let n = dim * rows;
        let values = match held {
            Held::FP32 => Values::FP32(vec![0.0; n]),
            Held::FP16 => Values::FP16(vec![FP16::default(); n]),
            Held::FP8E3M4 => Values::FP8E3M4 {
                codes: vec![E3M4::default(); n],
                scales: vec![1.0; rows],
            },
        };

        Sample { dim, values }
    }

    pub(crate) fn held(&self) -> Held {
        match &self.values {
            Values::FP32(_) => Held::FP32,
            Values::FP16(_) => Held::FP16,
            Values::FP8E3M4 { .. } => Held::FP8E3M4,
        }
    }

    /// Row `place` from `vector`.
    pub(crate) fn set(
        &mut self,
        place: usize,
        vector: &[f32],
    ) {
        let at = place * self.dim..(place + 1) * self.dim;

        match &mut self.values {
            Values::FP32(v) => FP32::from_f32s(vector, &mut v[at]),
            Values::FP16(v) => FP16::from_f32s(vector, &mut v[at]),
            Values::FP8E3M4 { codes, scales } => {
                let by = E3M4::scale(vector);
                E3M4::from_f32s(vector, by, &mut codes[at]);
                // Exact: a power of two, at most 2^126.
                scales[place] = by.recip();
            }
        }
    }

    /// Keeps the rows `keep` takes, in order.
    pub(crate) fn retain(
        &mut self,
        keep: impl Fn(usize) -> bool,
    ) {
        fn retain_rows<C: Copy>(
            values: &mut Vec<C>,
            dim: usize,
            keep: impl Fn(usize) -> bool,
        ) {
            let dim = dim.max(1);
            let rows = values.len() / dim;
            let mut to = 0;
            for row in 0..rows {
                if keep(row) {
                    values.copy_within(
                        row * dim..(row + 1) * dim,
                        to * dim,
                    );
                    to += 1;
                }
            }
            values.truncate(to * dim);
        }
        let dim = self.dim;

        match &mut self.values {
            Values::FP32(v) => retain_rows(v, dim, keep),
            Values::FP16(v) => retain_rows(v, dim, keep),
            Values::FP8E3M4 { codes, scales } => {
                retain_rows(codes, dim, &keep);
                retain_rows(scales, 1, &keep);
            }
        }
    }

    /// `rows` rows: the first as they are, any more of zeros.
    pub(crate) fn resize(
        &mut self,
        rows: usize,
    ) {
        let n = self.dim * rows;

        match &mut self.values {
            Values::FP32(v) => v.resize(n, 0.0),
            Values::FP16(v) => v.resize(n, FP16::default()),
            Values::FP8E3M4 { codes, scales } => {
                codes.resize(n, E3M4::default());
                scales.resize(rows, 1.0);
            }
        }
    }

    /// Row `i` as it is held, onto `out`: [`Held::row_bytes`]
    /// bytes, little-endian, an E3M4 row's scale last.
    pub(crate) fn write_row(
        &self,
        i: usize,
        out: &mut Vec<u8>,
    ) {
        let at = i * self.dim..(i + 1) * self.dim;

        match &self.values {
            Values::FP32(v) => {
                out.extend(
                    v[at].iter().flat_map(|x| x.to_le_bytes()),
                );
            }
            Values::FP16(v) => {
                out.extend(
                    v[at].iter().flat_map(|x| x.0.to_le_bytes()),
                );
            }
            Values::FP8E3M4 { codes, scales } => {
                out.extend(codes[at].iter().map(|c| c.to_bits()));
                out.extend(scales[i].to_le_bytes());
            }
        }
    }

    /// Row `place` from `bytes`, as [`write_row`](Self::write_row)
    /// of a sample held alike wrote them.
    pub(crate) fn read_row(
        &mut self,
        place: usize,
        bytes: &[u8],
    ) {
        let at = place * self.dim..(place + 1) * self.dim;
        assert_eq!(
            bytes.len(),
            self.held().row_bytes(self.dim),
            "pg_cubelet: a sample row's bytes"
        );

        match &mut self.values {
            Values::FP32(v) => {
                for (x, b) in v[at].iter_mut().zip(bytes.chunks(4)) {
                    *x = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            Values::FP16(v) => {
                for (x, b) in v[at].iter_mut().zip(bytes.chunks(2)) {
                    *x = FP16(u16::from_le_bytes([b[0], b[1]]));
                }
            }
            Values::FP8E3M4 { codes, scales } => {
                let (held, scale) = bytes.split_at(self.dim);
                for (c, &b) in codes[at].iter_mut().zip(held) {
                    *c = E3M4::from_bits(b);
                }
                scales[place] =
                    f32::from_le_bytes(scale.try_into().unwrap());
            }
        }
    }

    pub(crate) fn rows(&self) -> usize {
        let n = match &self.values {
            Values::FP32(v) => v.len(),
            Values::FP16(v) => v.len(),
            Values::FP8E3M4 { codes, .. } => codes.len(),
        };

        n / self.dim.max(1)
    }
}

impl kmeans::Sample for Sample {
    fn len(&self) -> usize {
        self.rows()
    }

    fn row<'a>(
        &'a self,
        i: usize,
        buf: &'a mut [f32],
    ) -> &'a [f32] {
        let at = i * self.dim..(i + 1) * self.dim;

        match &self.values {
            Values::FP32(v) => &v[at],
            Values::FP16(v) => {
                FP16::to_f32s(&v[at], buf);
                buf
            }
            Values::FP8E3M4 { codes, scales } => {
                E3M4::to_f32s(&codes[at], scales[i], buf);
                buf
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        kmeans::{KMeans, MAX_BATCH_ROWS, Sample as _, draw_sample},
        metric::Metric,
        rng::SplitMix64,
    };
    use super::*;

    /// `values` as a sample held as `held`, and as `f32` rows.
    fn trains_as_its_f32s(
        held: Held,
        values: &[f32],
        dim: usize,
    ) {
        let n = values.len() / dim;
        let mut sample = Sample::zeroed(held, dim, n);
        for (i, row) in values.chunks_exact(dim).enumerate() {
            sample.set(i, row);
        }
        let rows: Vec<&[f32]> = values.chunks_exact(dim).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for parallelism in [0, 4] {
                let rng = || draw_sample(n, MAX_BATCH_ROWS, 11).1;
                let held = KMeans::train_sample(
                    &sample,
                    dim,
                    40,
                    metric,
                    rng(),
                    parallelism,
                );
                let exact = KMeans::train_sample(
                    rows.as_slice(),
                    dim,
                    40,
                    metric,
                    rng(),
                    parallelism,
                );
                assert_eq!(
                    held.centroids, exact.centroids,
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
    }

    #[test]
    fn a_sample_of_halves_trains_as_its_f32s() {
        let (dim, n) = (24, 3_000);
        let mut rng = SplitMix64::new(7);
        // Halves below 2 in magnitude, either sign: finite, some
        // subnormal.
        let halves: Vec<FP16> = (0..n * dim)
            .map(|_| {
                let sign = if rng.next_bounded(2) == 1 {
                    0x8000
                } else {
                    0
                };
                FP16(rng.next_bounded(0x4000) as u16 | sign)
            })
            .collect();
        let mut values = vec![0f32; halves.len()];
        FP16::to_f32s(&halves, &mut values);
        trains_as_its_f32s(Held::FP16, &values, dim);
    }

    /// Rows of E3M4 values at a scale of their own, the largest in
    /// the binade the scale aims at: held exactly.
    #[test]
    fn a_sample_of_e3m4_values_trains_as_its_f32s() {
        let (dim, n) = (24, 3_000);
        let mut rng = SplitMix64::new(9);
        let mut values = vec![0f32; n * dim];
        for row in values.chunks_exact_mut(dim) {
            // Codes up to 0x6f (under 16), either sign; one in
            // [8, 16), from 0x60.
            let mut codes: Vec<E3M4> = (0..dim)
                .map(|_| {
                    let sign = (rng.next_bounded(2) as u8) << 7;
                    E3M4::from_bits(
                        rng.next_bounded(0x70) as u8 | sign,
                    )
                })
                .collect();
            codes[rng.next_bounded(dim as u32) as usize] =
                E3M4::from_bits(0x60 | rng.next_bounded(16) as u8);
            let scale = 2f32.powi(rng.next_bounded(60) as i32 - 30);
            E3M4::to_f32s(&codes, scale, row);
        }
        trains_as_its_f32s(Held::FP8E3M4, &values, dim);
    }

    /// A unit row held as E3M4 comes back within a thirty-second
    /// of each component, or of 2^-5 of the largest for a smaller
    /// one.
    #[test]
    fn a_unit_row_comes_back_within_a_thirty_second() {
        let dim = 768;
        let mut rng = SplitMix64::new(3);
        let mut row: Vec<f32> = (0..dim)
            .map(|_| rng.next_bounded(2_001) as f32 - 1_000.0)
            .collect();
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= norm);
        let top = row.iter().fold(0f32, |m, x| m.max(x.abs()));
        let mut sample = Sample::zeroed(Held::FP8E3M4, dim, 2);
        sample.set(1, &row);
        let mut buf = vec![0f32; dim];

        for (&x, &y) in row.iter().zip(sample.row(1, &mut buf)) {
            let room = x.abs().max(top / 32.0) / 32.0;
            assert!((x - y).abs() <= room, "{x} as {y}");
        }
    }

    fn within_spread(rows: &[Vec<f32>]) -> bool {
        let mut rounding = Rounding::new(rows[0].len());
        rows.iter().for_each(|row| rounding.add(row));

        rounding.within_spread()
    }

    /// Rows spread wide against E3M4's rounding pass, unit vectors
    /// or not; rows about a large offset, or in a narrow cone, do
    /// not, unit vectors or not.
    #[test]
    fn rounding_is_weighed_against_the_spread() {
        let dim = 64;
        let mut rng = SplitMix64::new(5);
        let mut rows_of = |make: &dyn Fn(f32, usize) -> f32| {
            (0..40)
                .map(|_| {
                    (0..dim)
                        .map(|i| {
                            let u = rng.next_bounded(2_001) as f32;
                            make(u / 1_000.0 - 1.0, i)
                        })
                        .collect()
                })
                .collect::<Vec<Vec<f32>>>()
        };
        let unit = |mut rows: Vec<Vec<f32>>| {
            for row in &mut rows {
                let norm =
                    row.iter().map(|x| x * x).sum::<f32>().sqrt();
                row.iter_mut().for_each(|x| *x /= norm);
            }

            rows
        };
        let passes = |rows: &[Vec<f32>]| within_spread(rows);
        let wide = rows_of(&|u, _| 30.0 * u);
        assert!(passes(&wide));
        assert!(passes(&unit(wide)));
        // Components of 100, give or take 1: a step is 4 there.
        let offset = rows_of(&|u, _| 100.0 + u);
        assert!(!passes(&offset));
        assert!(!passes(&unit(offset)));
        // One component a thousand times the rest.
        let cone = rows_of(&|u, i| {
            if i == 0 {
                1_000.0
            } else {
                u
            }
        });
        assert!(!passes(&cone));
        assert!(!passes(&unit(cone)));
        assert!(!Rounding::new(dim).within_spread());
        // One row has no spread; one E3M4 holds exactly has no
        // rounding either, nor do copies of it.
        assert!(!within_spread(&[vec![0.3, 0.7]]));
        assert!(within_spread(&[vec![0.5, -1.0]]));
        assert!(within_spread(&vec![vec![0.5, -1.0]; 9]));
        assert!(!within_spread(&vec![vec![0.3, 0.7]; 9]));
    }

    /// The gate is at 1% of the squared spread. Rows of 12 and one
    /// of two values a quarter apart, each `off` from one E3M4
    /// holds: each row is moved by `off` and lies an eighth from
    /// the mean, so rounding is `64 x off^2` of the spread.
    #[test]
    fn rounding_passes_up_to_a_hundredth_of_the_spread() {
        let rows = |off: f32| -> Vec<Vec<f32>> {
            (0..40)
                .map(|i| {
                    vec![12.0, 5.0 + 0.25 * (i % 2) as f32 + off]
                })
                .collect()
        };
        // 0.64% and 1.44%.
        assert!(within_spread(&rows(0.01)));
        assert!(!within_spread(&rows(0.015)));
        assert!(within_spread(&rows(0.0)));
    }

    /// E3M4 holds 3.9 rows for an `f32` one and 2 for a half one,
    /// so a full batch where the column's own values do not. A
    /// `vector` of 1 dimension and a `halfvec` of 4 or fewer are no
    /// larger than their E3M4 rows.
    #[test]
    fn e3m4_fits_more_rows_in_as_much_memory() {
        let (mb, dim) = (1u64 << 20, 768);
        let fit = |half, memory| {
            Fit::of(half, 1_000_000, 1_000, dim, memory)
        };
        let full = Some(100_000);
        let roomy = fit(false, 512 * mb);
        assert_eq!((roomy.own, roomy.e3m4), (100_000, full));
        assert_eq!(roomy.native, Held::FP32);
        assert_eq!(fit(true, 256 * mb).native, Held::FP16);
        assert_eq!(fit(true, 256 * mb).own, 100_000);
        assert_eq!(fit(false, 128 * mb).e3m4, full);
        assert_eq!(fit(true, 128 * mb).e3m4, full);
        assert!(fit(false, 128 * mb).own < 100_000);
        assert!(fit(true, 128 * mb).own < 100_000);
        let tight = fit(false, 64 * mb);
        assert_eq!(Held::FP8E3M4.row_bytes(dim), 772);
        assert_eq!((tight.own, tight.e3m4), (19_666, Some(76_206)));
        assert_eq!(tight.most(), 76_206);
        assert_eq!(tight.rows(Held::FP8E3M4), 76_206);
        assert_eq!(tight.rows(Held::FP32), 19_666);
        // A table smaller than the sample is held whole.
        let small = Fit::of(false, 5_000, 71, dim, 64 * mb);
        assert_eq!((small.own, small.e3m4), (5_000, Some(5_000)));
        // A row of 3 halves takes 6 bytes, as E3M4 7.
        let narrow = Fit::of(true, 5_000, 71, 3, 64 * mb);
        assert_eq!((narrow.e3m4, narrow.most()), (None, 5_000));
        assert_eq!(Fit::of(true, 5_000, 71, 4, mb).e3m4, None);
        assert!(Fit::of(true, 5_000, 71, 5, mb).e3m4.is_some());
        assert_eq!(Fit::of(false, 5_000, 71, 1, mb).e3m4, None);
        assert!(Fit::of(false, 5_000, 71, 2, mb).e3m4.is_some());
    }

    /// docs/reference.md's table: the least `cubelet.build_work_mem`
    /// in MB that holds a full batch ([`MAX_BATCH_ROWS`]) at 1,000
    /// lists, as the column's own values and as E3M4.
    #[test]
    fn the_docs_table_is_the_least_memory_for_a_full_batch() {
        let (mb, full) = (1u64 << 20, MAX_BATCH_ROWS);
        let fit = |half: bool, dim: usize, megabytes: u64| {
            Fit::of(half, full, 1_000, dim, megabytes * mb)
        };
        for (dim, vector, halfvec, e3m4) in [
            (384, 153, 79, 43),
            (768, 302, 156, 83),
            (1_024, 402, 206, 109),
            (1_536, 601, 308, 162),
            (2_000, 781, 400, 210),
        ] {
            for (half, own) in [(false, vector), (true, halfvec)] {
                assert_eq!(fit(half, dim, own).own, full, "{dim}");
                assert!(fit(half, dim, own - 1).own < full, "{dim}");
                let held = fit(half, dim, e3m4).e3m4;
                assert_eq!(held, Some(full), "{dim}");
                let short = fit(half, dim, e3m4 - 1).e3m4;
                assert!(short < Some(full), "{dim}");
            }
        }
    }

    /// A row written and read back is the row, bit for bit, in a
    /// sample resized to hold it.
    #[test]
    fn a_row_reads_back_as_written() {
        let (dim, n) = (7, 5);
        let mut rng = SplitMix64::new(21);
        let rows: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let scale = 10f32.powi(i - 2);
                (0..dim).map(|_| rng.next_f32() * scale).collect()
            })
            .collect();

        for held in [Held::FP32, Held::FP16, Held::FP8E3M4] {
            let mut from = Sample::zeroed(held, dim, rows.len());
            for (i, row) in rows.iter().enumerate() {
                from.set(i, row);
            }
            let mut to = Sample::zeroed(held, dim, 1);
            to.resize(rows.len());
            assert_eq!(to.rows(), rows.len());
            let mut bytes = Vec::new();
            // Backwards: a row lands at the place named.
            for i in (0..rows.len()).rev() {
                bytes.clear();
                from.write_row(i, &mut bytes);
                assert_eq!(bytes.len(), held.row_bytes(dim));
                to.read_row(i, &bytes);
            }
            let (mut a, mut b) = (vec![0f32; dim], vec![0f32; dim]);
            for i in 0..rows.len() {
                let (a, b) = (from.row(i, &mut a), to.row(i, &mut b));
                let bits = |r: &[f32]| -> Vec<u32> {
                    r.iter().map(|x| x.to_bits()).collect()
                };
                assert_eq!(bits(a), bits(b), "{held:?} row {i}");
            }
            to.resize(2);
            assert_eq!(to.rows(), 2);
        }
    }

    #[test]
    fn retain_keeps_the_rows_in_order() {
        let row = |i: usize| [1.0 - i as f32 / 4.0, 0.5];

        for held in [Held::FP32, Held::FP16, Held::FP8E3M4] {
            let mut s = Sample::zeroed(held, 2, 5);
            for i in 0..5 {
                s.set(i, &row(i));
            }
            s.retain(|i| i.is_multiple_of(2));
            assert_eq!(s.rows(), 3, "{held:?}");
            // The same rows as held, set alone.
            let mut want = Sample::zeroed(held, 2, 3);
            for (j, i) in [0, 2, 4].into_iter().enumerate() {
                want.set(j, &row(i));
            }
            let (mut a, mut b) = ([0f32; 2], [0f32; 2]);
            for j in 0..3 {
                assert_eq!(s.row(j, &mut a), want.row(j, &mut b));
            }
        }
    }
}
