//! The k-means sample, held as the column's own values: a
//! `vector`'s `f32`s or a `halfvec`'s halves ([`FP16`]).

#![forbid(unsafe_code)]

use super::kmeans;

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
    /// Rounded to the nearest halves
    /// ([`crate::vector::f32_to_halves`]): exact for a `halfvec`'s
    /// own values.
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

    pub(crate) const fn component_bytes(self) -> usize {
        match self {
            Held::FP32 => size_of::<FP32>(),
            Held::FP16 => size_of::<FP16>(),
        }
    }
}

/// The k-means sample as [`Held`] says, `dim` components a
/// row, filled by place ([`set`](Self::set)).
pub(crate) struct Sample {
    dim: usize,
    values: Values,
}

enum Values {
    FP32(Vec<FP32>),
    FP16(Vec<FP16>),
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
        };
        Sample { dim, values }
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
            let rows = values.len() / dim.max(1);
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
        }
    }

    pub(crate) fn rows(&self) -> usize {
        let n = match &self.values {
            Values::FP32(v) => v.len(),
            Values::FP16(v) => v.len(),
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        kmeans::{KMeans, MAX_SAMPLE_SIZE, Sample as _, draw_sample},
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
                let rng = || draw_sample(n, MAX_SAMPLE_SIZE, 11).1;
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

    #[test]
    fn retain_keeps_the_rows_in_order() {
        let row = |i: usize| [1.0 - i as f32 / 4.0, 0.5];
        for held in [Held::FP32, Held::FP16] {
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
