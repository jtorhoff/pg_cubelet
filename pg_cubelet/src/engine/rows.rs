//! A batch of the k-means sample, held as the column's own values:
//! a `vector`'s `f32`s or a `halfvec`'s FP16s ([`FP16`]), or for a
//! cosine index normalized, as `f32`s for either. A sample of
//! [`MIN_E3M4_DIM`] dimensions or more is held as E3M4 bytes
//! instead, whatever the memory: a quarter of an `f32` row, so a
//! batch is more rows where a full one does not fit ([`Fit`]).
//! Each row is held less a center the count drew or as it is,
//! whichever is the shorter, as it is where the squares of both
//! overflow or vanish (this module's own rule, from no paper), and
//! E3M4 moves it by about 2^-5 of that length at most: each
//! component of what is held by 2^-5 of itself, or 2^-10 of the
//! largest where that is more, under 2^-4 in all at an index's
//! most dimensions. So neither an offset the rows share nor a
//! group of them far off rounds the rows near the origin or the
//! center away.

#![forbid(unsafe_code)]

use std::sync::Arc;

use super::{distance, kmeans};
use crate::vector::E3M4;

/// The least dimensions a sample is held as E3M4 at. Below, the
/// rows of one of many lists lie close next to E3M4's rounding of
/// their distance from the center, and an E3M4 row saves less.
pub(crate) const MIN_E3M4_DIM: usize = 32;

/// A component held as itself: an IEEE 754 binary32, named beside
/// [`FP16`].
pub(crate) type FP32 = f32;

/// A `halfvec` component's binary16 bits, half an `f32`'s bytes. See
/// [`crate::vector::FP16`].
pub(crate) use crate::vector::FP16;

/// How the k-means sample holds a row's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    FP32,
    /// FP16s: a `halfvec` column.
    FP16,
    /// An E3M4 byte a component of the row, or of the row less the
    /// sample's center, read times the row's own power of two (an
    /// `f32` a row), so a row of any scale keeps 4 mantissa bits:
    /// either column, rounded.
    FP8E3M4,
}

impl Held {
    /// The column's own values: a `halfvec`'s FP16s (`half`), a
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
    /// Rows that fit as E3M4, as many or more; `None` below
    /// [`MIN_E3M4_DIM`]: never held so.
    e3m4: Option<usize>,
}

impl Fit {
    /// Of `live` rows whose own values are FP16s if `half`, in
    /// `memory` bytes.
    pub(crate) fn of(
        half: bool,
        live: usize,
        n_lists: u32,
        dim: usize,
        memory: u64,
    ) -> Fit {
        let rows = |held: Held, memory| {
            kmeans::batch_size(
                live,
                n_lists,
                dim,
                held.row_bytes(dim),
                memory,
            )
        };
        let native = Held::native(half);
        // The center, and a row less it as it is encoded.
        let center = 2 * (dim * size_of::<f32>()) as u64;
        let e3m4 = (dim >= MIN_E3M4_DIM).then(|| {
            rows(Held::FP8E3M4, memory.saturating_sub(center))
        });

        Fit {
            native,
            own: rows(native, memory),
            e3m4,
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
    /// The codes are of the row less `center`, which a read adds
    /// back, or where the scale is negative of the row itself;
    /// `less` holds a row less the center as it is encoded.
    FP8E3M4 {
        codes: Vec<E3M4>,
        scales: Vec<f32>,
        center: Arc<[f32]>,
        less: Vec<f32>,
    },
}

#[cfg(test)]
thread_local! {
    /// TEST-ONLY: [`Sample::try_resize`] refuses.
    pub(crate) static REFUSE_RESIZE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

impl Sample {
    /// `rows` rows of zeros held as `held`, which is not E3M4: an
    /// E3M4 sample is [`about`](Self::about) a center (panics).
    pub(crate) fn zeroed(
        held: Held,
        dim: usize,
        rows: usize,
    ) -> Sample {
        let n = dim * rows;
        let values = match held {
            Held::FP32 => Values::FP32(vec![0.0; n]),
            Held::FP16 => Values::FP16(vec![FP16::default(); n]),
            Held::FP8E3M4 => {
                unreachable!("pg_cubelet: E3M4 without a center")
            }
        };

        Sample { dim, values }
    }

    /// `rows` rows as E3M4 about `center`, each the center.
    pub(crate) fn about(
        center: Arc<[f32]>,
        rows: usize,
    ) -> Sample {
        let dim = center.len();
        let values = Values::FP8E3M4 {
            codes: vec![E3M4::default(); dim * rows],
            scales: vec![1.0; rows],
            center,
            less: vec![0.0; dim],
        };

        Sample { dim, values }
    }

    /// `rows` rows held as this sample's are, about its center.
    pub(crate) fn like(
        &self,
        rows: usize,
    ) -> Sample {
        match &self.values {
            Values::FP8E3M4 { center, .. } => {
                Sample::about(Arc::clone(center), rows)
            }
            Values::FP32(_) | Values::FP16(_) => {
                Sample::zeroed(self.held(), self.dim, rows)
            }
        }
    }

    /// Whether `other`'s rows are about the same center as this
    /// sample's, the one `Arc` (a row's E3M4 bytes mean a row only
    /// beside its center); samples of no center are (FP32 with
    /// FP16 too: the form is checked apart).
    pub(crate) fn same_center(
        &self,
        other: &Sample,
    ) -> bool {
        match (&self.values, &other.values) {
            (
                Values::FP8E3M4 { center: a, .. },
                Values::FP8E3M4 { center: b, .. },
            ) => Arc::ptr_eq(a, b),
            (
                Values::FP8E3M4 { .. },
                Values::FP32(_) | Values::FP16(_),
            )
            | (
                Values::FP32(_) | Values::FP16(_),
                Values::FP8E3M4 { .. },
            ) => false,
            (
                Values::FP32(_) | Values::FP16(_),
                Values::FP32(_) | Values::FP16(_),
            ) => true,
        }
    }

    /// Bytes a row takes as it is held ([`Held::row_bytes`]).
    pub(crate) fn row_bytes(&self) -> usize {
        self.held().row_bytes(self.dim)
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
        // internal: a column's rows are of its dimensions.
        assert_eq!(
            vector.len(),
            self.dim,
            "pg_cubelet: a sample row's dimensions"
        );

        match &mut self.values {
            Values::FP32(v) => v[at].copy_from_slice(vector),
            Values::FP16(v) => FP16::from_f32s(vector, &mut v[at]),
            Values::FP8E3M4 {
                codes,
                scales,
                center,
                less,
            } => {
                for ((d, &x), &c) in
                    less.iter_mut().zip(vector).zip(center.iter())
                {
                    *d = x - c;
                }
                // The shorter rounds the least. Less the center only
                // where that square is the smaller, so finite: under
                // 2^64 a component, too little to carry the center
                // past an `f32`.
                let own = distance::dot(vector, vector)
                    <= distance::dot(less, less);
                let held = if own {
                    vector
                } else {
                    less
                };
                let by = E3M4::scale(held);
                E3M4::from_f32s(held, by, &mut codes[at]);
                // Exact: a power of two, at most 2^126.
                let scale = by.recip();
                scales[place] = if own {
                    -scale
                } else {
                    scale
                };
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
            Values::FP8E3M4 { codes, scales, .. } => {
                retain_rows(codes, dim, &keep);
                retain_rows(scales, 1, &keep);
            }
        }
    }

    /// [`resize`](Self::resize) to more rows, `false` where the
    /// memory is not to be had: a failed allocation aborts the
    /// backend, and the server restarts.
    pub(crate) fn try_resize(
        &mut self,
        rows: usize,
    ) -> bool {
        #[cfg(test)]
        if REFUSE_RESIZE.get() {
            return false;
        }
        let Some(n) = self.dim.checked_mul(rows) else {
            return false;
        };
        let reserved = match &mut self.values {
            Values::FP32(v) => {
                v.try_reserve_exact(n.saturating_sub(v.len())).is_ok()
            }
            Values::FP16(v) => {
                v.try_reserve_exact(n.saturating_sub(v.len())).is_ok()
            }
            Values::FP8E3M4 { codes, scales, .. } => {
                let more = rows.saturating_sub(scales.len());

                codes
                    .try_reserve_exact(n.saturating_sub(codes.len()))
                    .is_ok()
                    && scales.try_reserve_exact(more).is_ok()
            }
        };
        if reserved {
            self.resize(rows);
        }

        reserved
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
            Values::FP8E3M4 { codes, scales, .. } => {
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
                    v[at]
                        .iter()
                        .flat_map(|x| x.to_bits().to_le_bytes()),
                );
            }
            Values::FP8E3M4 { codes, scales, .. } => {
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
                    *x = FP16::from_bits(u16::from_le_bytes([
                        b[0], b[1],
                    ]));
                }
            }
            Values::FP8E3M4 { codes, scales, .. } => {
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
            Values::FP8E3M4 {
                codes,
                scales,
                center,
                ..
            } => {
                let scale = scales[i];
                E3M4::to_f32s(&codes[at], scale.abs(), buf);
                if scale > 0.0 {
                    for (x, &c) in buf.iter_mut().zip(center.iter()) {
                        *x += c;
                    }
                }
                buf
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        groups::MIN_LISTS,
        kmeans::{
            KMeans, MAX_BATCH_ROWS, MAX_ITERATIONS, Sample as _,
            TrainConfig, draw_sample,
        },
        metric::Metric,
        rng::SplitMix64,
    };
    use super::*;

    /// `rows` rows of zeros held as `held`: as E3M4, about the
    /// origin.
    fn zeros(
        held: Held,
        dim: usize,
        rows: usize,
    ) -> Sample {
        match held {
            Held::FP8E3M4 => {
                Sample::about(vec![0.0; dim].into(), rows)
            }
            Held::FP32 | Held::FP16 => {
                Sample::zeroed(held, dim, rows)
            }
        }
    }

    /// A sample the memory cannot hold is refused and left as it
    /// was; one it can is resized.
    #[test]
    fn a_sample_the_memory_cannot_hold_is_refused() {
        for held in [Held::FP32, Held::FP16, Held::FP8E3M4] {
            let mut sample = zeros(held, 8, 2);
            assert!(!sample.try_resize(usize::MAX / 64), "{held:?}");
            assert!(!sample.try_resize(usize::MAX), "{held:?}");
            assert_eq!(sample.rows(), 2, "{held:?}");
            assert!(sample.try_resize(5), "{held:?}");
            assert_eq!(sample.rows(), 5, "{held:?}");
        }
    }

    /// `values` as a sample held as `held`, and as `f32` rows.
    fn trains_as_its_f32s(
        held: Held,
        values: &[f32],
        dim: usize,
    ) {
        let n = values.len() / dim;
        let mut sample = zeros(held, dim, n);
        for (i, row) in values.chunks_exact(dim).enumerate() {
            sample.set(i, row);
        }
        let rows: Vec<&[f32]> = values.chunks_exact(dim).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for parallelism in [0, 4] {
                let rng = || draw_sample(n, MAX_BATCH_ROWS, 11).1;
                let config = TrainConfig {
                    dim,
                    n_lists: 40,
                    metric,
                    parallelism,
                    iterations: MAX_ITERATIONS,
                    grouped_from: MIN_LISTS,
                };
                let held =
                    KMeans::train_sample(&sample, config, rng());
                let exact = KMeans::train_sample(
                    rows.as_slice(),
                    config,
                    rng(),
                );
                assert_eq!(
                    held.centroids, exact.centroids,
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
    }

    #[test]
    fn a_sample_of_fp16s_trains_as_its_f32s() {
        let (dim, n) = (24, 3_000);
        let mut rng = SplitMix64::new(7);
        // FP16s below 2 in magnitude, either sign: finite, some
        // subnormal.
        let codes: Vec<FP16> = (0..n * dim)
            .map(|_| {
                let sign = if rng.next_bounded(2) == 1 {
                    0x8000
                } else {
                    0
                };
                FP16::from_bits(
                    rng.next_bounded(0x4000) as u16 | sign,
                )
            })
            .collect();
        let mut values = vec![0f32; codes.len()];
        FP16::to_f32s(&codes, &mut values);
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
        let mut sample = zeros(Held::FP8E3M4, dim, 2);
        sample.set(1, &row);
        let mut buf = vec![0f32; dim];

        for (&x, &y) in row.iter().zip(sample.row(1, &mut buf)) {
            let room = x.abs().max(top / 32.0) / 32.0;
            assert!((x - y).abs() <= room, "{x} as {y}");
        }
    }

    /// Rows about a center held as E3M4 come back within 2^-5 of
    /// their distance from it, however far it is from the origin:
    /// at an offset of 1,000 a step of a row's own E3M4 is 32.
    #[test]
    fn a_row_comes_back_within_a_thirty_second_of_the_center() {
        let dim = 64;
        let mut rng = SplitMix64::new(13);
        let mut noise = || rng.next_f32() * 2.0 - 1.0;
        for offset in [0.0, 1_000.0, -3e15] {
            let center: Vec<f32> =
                (0..dim).map(|i| offset + i as f32).collect();
            let mut sample = Sample::about(center.clone().into(), 4);
            let mut buf = vec![0f32; dim];
            for i in 0..4 {
                let row: Vec<f32> = center
                    .iter()
                    .map(|c| {
                        c + noise() * offset.abs().max(1.0) / 1e3
                    })
                    .collect();
                sample.set(i, &row);
                let back = sample.row(i, &mut buf);
                let (mut moved, mut off) = (0f64, 0f64);
                for ((&x, &y), &c) in
                    row.iter().zip(back).zip(&center)
                {
                    moved += f64::from(x - y).powi(2);
                    off += f64::from(x - c).powi(2);
                }
                assert!(
                    moved.sqrt() <= off.sqrt() / 32.0,
                    "{offset}: {moved} of {off}"
                );
            }
        }
    }

    /// A row is held about the nearer of the center and the origin,
    /// a zero row as itself, and reads back from its bytes so.
    #[test]
    fn a_row_is_held_about_the_nearer_of_center_and_origin() {
        let center: Arc<[f32]> = vec![1_000.0; 32].into();
        let mut sample = Sample::about(center, 4);
        let near = |by: f32| -> Vec<f32> {
            (0..32).map(|i| by + (i as f32).sin()).collect()
        };
        let rows =
            [near(0.0), near(1_000.0), vec![0.0; 32], near(-9e20)];
        let mut back = sample.like(4);
        let mut bytes = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            sample.set(i, row);
            bytes.clear();
            sample.write_row(i, &mut bytes);
            back.read_row(i, &bytes);
        }
        let mut buf = vec![0f32; 32];
        for sample in [&sample, &back] {
            for (i, room) in [(0, 0.04), (1, 0.04), (2, 0.0)] {
                let got = sample.row(i, &mut buf);
                assert!(
                    got.iter()
                        .zip(&rows[i])
                        .all(|(x, y)| (x - y).abs() <= room),
                    "row {i}: {got:?}"
                );
            }
            // Its square overflows.
            let got = sample.row(3, &mut buf);
            assert!(
                got.iter().all(|x| (x / -9e20 - 1.0).abs() < 0.04)
            );
        }
    }

    /// A row of 2,000 components, one large and the rest rounded to
    /// 0, is E3M4's worst: moved by more than 2^-5 of its distance
    /// from the center, by less than 2^-4.
    #[test]
    fn a_row_of_tiny_components_moves_by_less_than_a_sixteenth() {
        let mut row = vec![0.99 / 1_024.0; 2_000];
        row[0] = 1.0;
        let mut sample = zeros(Held::FP8E3M4, 2_000, 1);
        sample.set(0, &row);
        let mut buf = vec![0f32; 2_000];
        let back = sample.row(0, &mut buf);
        let squared = |x: f32, y: f32| f64::from(x - y).powi(2);
        let moved: f64 =
            row.iter().zip(back).map(|(&x, &y)| squared(x, y)).sum();
        let off: f64 = row.iter().map(|&x| squared(x, 0.0)).sum();
        let share = (moved / off).sqrt();

        assert!((0.04..1.0 / 16.0).contains(&share), "{share}");
    }

    /// A row and a center at either end of an `f32` leave the row
    /// finite, its small components within their rounding.
    #[test]
    fn a_row_past_an_f32_from_the_center_stays_finite() {
        let mut row = vec![f32::MAX / 4.0; 32];
        row[0] = f32::MAX;
        for of in [-f32::MAX, 0.6 * f32::MAX, f32::MAX] {
            let mut sample = Sample::about(vec![of; 32].into(), 1);
            sample.set(0, &row);
            let mut buf = vec![0f32; 32];
            let back = sample.row(0, &mut buf);
            assert!(back.iter().all(|x| x.is_finite()), "{of}");
            let room = f32::MAX / 4.0 / 32.0;
            assert!((back[1] - row[1]).abs() <= room, "{of}");
        }
        // Next to the center, so held less it.
        for of in [-f32::MAX, f32::MAX] {
            let row = [of - of.signum() * 2f32.powi(107); 32];
            let mut sample = Sample::about(vec![of; 32].into(), 1);
            sample.set(0, &row);
            let mut buf = vec![0f32; 32];
            let back = sample.row(0, &mut buf);
            assert!(back.iter().all(|x| x.is_finite()), "{of}");
        }
        let mut sample = Sample::about(vec![f32::MAX; 32].into(), 1);
        sample.set(0, &[f32::MAX; 32]);
        let mut buf = vec![0f32; 32];
        assert!(
            sample.row(0, &mut buf).iter().all(|x| x.is_finite())
        );
        // Its own square overflows, less the center it does not.
        let mut sample = Sample::about(vec![1e20; 32].into(), 1);
        sample.set(0, &[1.0001e20; 32]);
        let back = sample.row(0, &mut buf);
        assert!((back[0] / 1.0001e20 - 1.0).abs() < 1e-5);
    }

    /// A row of another length is refused however it is held.
    #[test]
    fn a_sample_refuses_a_row_of_another_length() {
        for held in [Held::FP32, Held::FP16, Held::FP8E3M4] {
            for len in [3, 5] {
                let caught = std::panic::catch_unwind(|| {
                    zeros(held, 4, 1).set(0, &vec![1.0; len]);
                })
                .expect_err("a row of another length");
                let said = caught
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_default();
                assert!(said.contains("dimensions"), "{said}");
            }
        }
    }

    /// Samples are about the same center only of the one `Arc`, or
    /// of none: E3M4 against FP32 or FP16 is not, in either order.
    #[test]
    fn same_center_is_the_one_arc() {
        let center: Arc<[f32]> = vec![1.0; 4].into();
        let a = Sample::about(Arc::clone(&center), 1);
        let copy = Sample::about(center.to_vec().into(), 1);
        let f32s = Sample::zeroed(Held::FP32, 4, 1);
        let f16s = Sample::zeroed(Held::FP16, 4, 2);
        assert!(a.same_center(&a.like(3)));
        assert!(a.same_center(&Sample::about(center, 2)));
        assert!(!a.same_center(&copy));
        assert!(!a.same_center(&f32s) && !f32s.same_center(&a));
        assert!(!f16s.same_center(&a));
        assert!(f32s.same_center(&f16s) && f16s.same_center(&f32s));
    }

    /// A sample like another holds as it does, about its center.
    #[test]
    fn a_sample_like_another_is_about_its_center() {
        let center: Arc<[f32]> = vec![100.0; 32].into();
        let row = [100.5f32; 32];
        let mut a = Sample::about(center, 2);
        let mut b = a.like(1);
        a.set(1, &row);
        b.set(0, &row);
        let (mut x, mut y) = ([0f32; 32], [0f32; 32]);
        assert_eq!(b.held(), Held::FP8E3M4);
        assert_eq!(b.rows(), 1);
        assert_eq!(a.row(1, &mut x), b.row(0, &mut y));
        assert_eq!(y, row);
        for held in [Held::FP32, Held::FP16] {
            let like = Sample::zeroed(held, 3, 2).like(5);
            assert_eq!((like.held(), like.rows()), (held, 5));
        }
    }

    /// E3M4 holds 3.9 rows for an `f32` one and 2 for an FP16 one,
    /// so a full batch where the column's own values do not, less
    /// the center and a row less it. Below [`MIN_E3M4_DIM`] no
    /// sample is held as E3M4.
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
        assert_eq!((tight.own, tight.e3m4), (15_607, Some(60_469)));
        assert_eq!(tight.most(), 60_469);
        assert_eq!(tight.rows(Held::FP8E3M4), 60_469);
        assert_eq!(tight.rows(Held::FP32), 15_607);
        // A table smaller than the sample is held whole.
        let small = Fit::of(false, 5_000, 71, dim, 64 * mb);
        assert_eq!((small.own, small.e3m4), (5_000, Some(5_000)));
        let narrow = Fit::of(true, 5_000, 71, 31, 64 * mb);
        assert_eq!((narrow.e3m4, narrow.most()), (None, 5_000));
        for half in [false, true] {
            assert_eq!(Fit::of(half, 5_000, 71, 31, mb).e3m4, None);
            assert!(Fit::of(half, 5_000, 71, 32, mb).e3m4.is_some());
        }
    }

    /// An E3M4 fit is of the memory less the center and a row less
    /// it (`2 x dim x 4` bytes): `batch_size` of the memory less
    /// that. Short of the charge, the least batch.
    #[test]
    fn e3m4_is_charged_the_center_and_a_row_less_it() {
        let (live, lists, dim) = (1_000_000, 1_000, 64);
        let charge = (2 * dim * 4) as u64;
        let row = Held::FP8E3M4.row_bytes(dim);
        for memory in [1u64 << 20, 7 << 20, 64 << 20] {
            let want = kmeans::batch_size(
                live,
                lists,
                dim,
                row,
                memory - charge,
            );
            let fit = Fit::of(false, live, lists, dim, memory);
            assert_eq!(fit.e3m4, Some(want), "{memory}");
        }
        // Premise: between the least batch and a full one, the
        // charge is rows.
        let mid = 7 << 20;
        let of = |m| kmeans::batch_size(live, lists, dim, row, m);
        assert!(of(mid - charge) < of(mid), "premise");
        // Short of the charge: the least batch, as of no memory.
        let least = kmeans::batch_size(live, lists, dim, row, 0);
        let short = Fit::of(false, live, lists, dim, charge - 1);
        assert_eq!(short.e3m4, Some(least));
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
            (384, 159, 85, 49),
            (768, 314, 168, 95),
            (1_024, 418, 222, 125),
            (1_536, 625, 332, 186),
            (2_000, 813, 431, 241),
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
            let mut from = zeros(held, dim, rows.len());
            for (i, row) in rows.iter().enumerate() {
                from.set(i, row);
            }
            let mut to = from.like(1);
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
            let mut s = zeros(held, 2, 5);
            for i in 0..5 {
                s.set(i, &row(i));
            }
            s.retain(|i| i.is_multiple_of(2));
            assert_eq!(s.rows(), 3, "{held:?}");
            // The same rows as held, set alone.
            let mut want = zeros(held, 2, 3);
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
