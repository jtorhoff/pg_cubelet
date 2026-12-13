//! The build's vectors by row number, so k-means, assignment and
//! calibration need not hold them all. A `halfvec` column's rows are
//! held as halves ([`FP16`]): what they read back as `f32`s is what
//! the column holds.

#![forbid(unsafe_code)]

use std::ops::ControlFlow;

pub(crate) trait Rows {
    fn len(&self) -> usize;

    fn dim(&self) -> usize;

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    );

    /// Consecutive batches of at most `batch` rows, in row order,
    /// until `f` breaks.
    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    );

    /// Every batch of [`batches_while`](Self::batches_while).
    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        self.batches_while(batch, &mut |b| {
            f(b);
            ControlFlow::Continue(())
        });
    }
}

impl Rows for Vec<&[f32]> {
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn dim(&self) -> usize {
        self.first().map_or(0, |v| v.len())
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.extend_from_slice(self[row]);
    }

    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    ) {
        for chunk in self.chunks(batch.max(1)) {
            if f(chunk).is_break() {
                return;
            }
        }
    }
}

/// `rows`' vectors back to back, in `rows`' order, read in row
/// order: a spilled build then reads its file forward.
pub(crate) fn gather(
    from: &dyn Rows,
    rows: &[usize],
) -> Vec<f32> {
    let dim = from.dim();
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_unstable_by_key(|&i| rows[i]);
    let mut out = vec![0.0; rows.len() * dim];
    let mut v = Vec::with_capacity(dim);
    for i in order {
        from.read(rows[i], &mut v);
        out[i * dim..(i + 1) * dim].copy_from_slice(&v);
    }
    out
}

/// Bytes of `f32`s a batch of rows held as `f32`s is made into at
/// once, scaled by a narrower component's width (32 MiB for halves,
/// 16 for bytes): the buffer saves what the held copy saves. A batch
/// may hold fewer rows than asked.
const CONVERTED_BATCH_BYTES: usize = 64 << 20;

/// [`Rows::batches_while`] for `rows` rows held as `held`:
/// `fill(first, out)` writes rows `first..` into `out` as `f32`s,
/// `dim` a row, first to last.
pub(crate) fn converted_batches(
    rows: usize,
    dim: usize,
    held: Held,
    batch: usize,
    f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    fill: &mut dyn FnMut(usize, &mut [f32]),
) {
    if rows == 0 {
        return;
    }
    let cap = CONVERTED_BATCH_BYTES * held.component_bytes()
        / size_of::<f32>();
    let row_bytes = dim * size_of::<f32>();
    let batch = batch.min(cap / row_bytes).min(rows).max(1);
    let mut buf = vec![0.0f32; batch * dim];
    let mut done = 0;
    while done < rows {
        let n = batch.min(rows - done);
        let out = &mut buf[..n * dim];
        fill(done, out);
        let refs: Vec<&[f32]> = out.chunks_exact(dim).collect();
        if f(&refs).is_break() {
            return;
        }
        done += n;
    }
}

/// A component held as itself: an IEEE 754 binary32, named beside
/// [`FP16`] and [`FP8Unit`].
pub(crate) type FP32 = f32;

/// How the build holds one component: a row at a time, into and
/// out of `f32`s.
pub(crate) trait Component: Copy + Default {
    /// This component's [`Held`] kind: the one whose
    /// [`component_bytes`](Held::component_bytes) is
    /// `size_of::<Self>()` (checked in [`ChunkedRows::new`]).
    const HELD: Held;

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
    const HELD: Held = Held::FP32;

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

/// A `halfvec` component's binary16 bits, half an `f32`'s bytes.
pub(crate) type FP16 = u16;

impl Component for FP16 {
    const HELD: Held = Held::FP16;

    /// Each of `xs` came from a half
    /// ([`crate::vector::f32_to_halves`]).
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
        crate::vector::u16s_to_f32(held, out);
    }
}

/// A component held as one byte (`precision = f8unit`): an 8-bit
/// UNORM `u = b / 255` over [0, 1], read as `x = 2u - 1` over [-1, 1]
/// (a step of 2/255; no code is 0, which reads as +1/255). The build
/// and inserts refuse a row that is not a unit vector
/// ([`super::options::Precision::check_row`]), so nothing saturates
/// but by rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FP8Unit(u8);

impl FP8Unit {
    pub(crate) const ZERO: FP8Unit = FP8Unit(0);

    #[cfg(test)]
    pub(crate) fn from_bits(bits: u8) -> FP8Unit {
        FP8Unit(bits)
    }

    /// The byte nearest `255 u` for `u = (x + 1) / 2`, ties to even
    /// (`255 u` is exact in `f64`); below 0 and NaN 0, past 1 255.
    /// Branch-free, so a row's loop vectorizes: `as u8` saturates,
    /// NaN to 0, which is the clamp.
    fn encode(x: FP32) -> FP8Unit {
        FP8Unit(
            (f64::from((x + 1.0) * 0.5) * 255.0).round_ties_even()
                as u8,
        )
    }

    /// `2 b / 255 - 1`, the division rounded once.
    fn decode(self) -> FP32 {
        f32::from(self.0) / 255.0 * 2.0 - 1.0
    }
}

impl Component for FP8Unit {
    const HELD: Held = Held::FP8Unit;

    fn from_f32s(
        xs: &[FP32],
        out: &mut [Self],
    ) {
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = FP8Unit::encode(x);
        }
    }

    fn to_f32s(
        held: &[Self],
        out: &mut [FP32],
    ) {
        for (x, &b) in out.iter_mut().zip(held) {
            *x = b.decode();
        }
    }
}

/// How the build holds a row's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    FP32,
    /// Halves: a `halfvec` column, or `precision = f16`.
    FP16,
    /// [`FP8Unit`]: `precision = f8unit`.
    FP8Unit,
}

/// Scratch for [`Held::round_trip_error`].
#[derive(Default)]
pub(crate) struct RoundTrip {
    halves: Vec<FP16>,
    bytes: Vec<FP8Unit>,
    back: Vec<FP32>,
}

impl Held {
    /// `(|x' - x|, |x|)` in `f64` for `x` held as this (`x'`): how
    /// far the held copy is from the row, for calibration's bound
    /// (`calibrate::Rounding`).
    pub(crate) fn round_trip_error(
        self,
        x: &[FP32],
        scratch: &mut RoundTrip,
    ) -> (f64, f64) {
        let back = &mut scratch.back;
        back.clear();
        back.resize(x.len(), 0.0);
        match self {
            Held::FP32 => back.copy_from_slice(x),
            Held::FP16 => {
                scratch.halves.resize(x.len(), 0);
                FP16::from_f32s(x, &mut scratch.halves);
                FP16::to_f32s(&scratch.halves, back);
            }
            Held::FP8Unit => {
                scratch.bytes.resize(x.len(), FP8Unit::ZERO);
                FP8Unit::from_f32s(x, &mut scratch.bytes);
                FP8Unit::to_f32s(&scratch.bytes, back);
            }
        }
        let square = |a: f64| a * a;
        let err: f64 = x
            .iter()
            .zip(back.iter())
            .map(|(&a, &b)| square(f64::from(a) - f64::from(b)))
            .sum();
        let norm: f64 = x.iter().map(|&a| square(f64::from(a))).sum();
        (err.sqrt(), norm.sqrt())
    }

    pub(crate) const fn component_bytes(self) -> usize {
        match self {
            Held::FP32 => size_of::<FP32>(),
            Held::FP16 => size_of::<FP16>(),
            Held::FP8Unit => size_of::<FP8Unit>(),
        }
    }
}

/// Rows in fixed-size chunks: growing copies at most the first
/// chunk, unlike one `Vec`. A chunk is the same bytes at every
/// precision, so a narrower component holds more rows a chunk.
pub(crate) struct ChunkedRows<C = FP32> {
    dim: usize,
    rows: usize,
    chunks: Vec<Vec<C>>,
}

/// A chunk's bytes a component of a row: 4,096 rows of `f32`.
const CHUNK_BYTES: usize = 4096 * size_of::<FP32>();

impl<C: Component> ChunkedRows<C> {
    /// Rows a chunk: 4,096 `f32`, 8,192 halves, 16,384 bytes.
    const CHUNK_ROWS: usize = CHUNK_BYTES / size_of::<C>();

    /// `C::HELD`'s width is `C`'s: converted batches are sized by
    /// it.
    const HELD_IS_C: () =
        assert!(C::HELD.component_bytes() == size_of::<C>());

    pub(crate) fn new(dim: usize) -> Self {
        let () = Self::HELD_IS_C;
        Self {
            dim,
            rows: 0,
            chunks: Vec::new(),
        }
    }

    pub(crate) fn push(
        &mut self,
        vector: &[f32],
    ) {
        debug_assert_eq!(vector.len(), self.dim);
        if self.rows.is_multiple_of(Self::CHUNK_ROWS) {
            // The first chunk grows as rows come, so a small table
            // reserves no full chunk; later ones are reserved whole.
            self.chunks.push(if self.rows == 0 {
                Vec::new()
            } else {
                Vec::with_capacity(Self::CHUNK_ROWS * self.dim)
            });
        }
        let chunk =
            self.chunks.last_mut().expect("a chunk was just pushed");
        let at = chunk.len();
        chunk.resize(at + self.dim, C::default());
        C::from_f32s(vector, &mut chunk[at..]);
        self.rows += 1;
    }

    pub(crate) fn held(
        &self,
        row: usize,
    ) -> &[C] {
        let at = (row % Self::CHUNK_ROWS) * self.dim;
        &self.chunks[row / Self::CHUNK_ROWS][at..at + self.dim]
    }

    /// `rows`' components as held, `dim` a row, in `rows`' order.
    pub(crate) fn gather_held(
        &self,
        rows: &[usize],
    ) -> Vec<C> {
        let mut out = Vec::with_capacity(rows.len() * self.dim);
        for &row in rows {
            out.extend_from_slice(self.held(row));
        }
        out
    }
}

impl ChunkedRows {
    pub(crate) fn row(
        &self,
        row: usize,
    ) -> &[f32] {
        self.held(row)
    }
}

/// A component held in another form than `f32`: its rows read back
/// converted.
pub(crate) trait Converted: Component {}

impl Converted for FP16 {}
impl Converted for FP8Unit {}

impl<C: Converted> Rows for ChunkedRows<C> {
    fn len(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.resize(self.dim, 0.0);
        C::to_f32s(self.held(row), out);
    }

    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    ) {
        converted_batches(
            self.rows,
            self.dim,
            C::HELD,
            batch,
            f,
            &mut |first, out| {
                for (i, row) in
                    out.chunks_exact_mut(self.dim).enumerate()
                {
                    C::to_f32s(self.held(first + i), row);
                }
            },
        );
    }
}

impl Rows for ChunkedRows {
    fn len(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.extend_from_slice(self.row(row));
    }

    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    ) {
        let batch = batch.max(1);
        let mut refs: Vec<&[f32]> =
            Vec::with_capacity(batch.min(self.rows));
        for row in 0..self.rows {
            refs.push(self.row(row));
            if refs.len() == batch {
                if f(&refs).is_break() {
                    return;
                }
                refs.clear();
            }
        }
        if !refs.is_empty() {
            let _ = f(&refs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_returns_rows_in_the_order_asked() {
        let rows: Vec<Vec<f32>> =
            (0..10).map(|i| vec![i as f32, -(i as f32)]).collect();
        let refs: Vec<&[f32]> =
            rows.iter().map(Vec::as_slice).collect();
        assert_eq!(
            gather(&refs, &[7, 2, 9, 2]),
            [7.0, -7.0, 2.0, -2.0, 9.0, -9.0, 2.0, -2.0]
        );
        assert!(gather(&refs, &[]).is_empty());
    }

    /// `batches_while` stops at the batch that breaks, for rows held
    /// as themselves, as `f32`s and converted, and a later call reads
    /// from the start.
    #[test]
    fn batches_stop_where_they_break() {
        let row = |i: usize| [i as f32, 0.5, -1.0];
        // Bytes hold [-1, 1]: their first component is the row's
        // sign, alternating, instead.
        let sign = |i: usize| {
            if i.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let mut fp32 = ChunkedRows::<FP32>::new(3);
        let mut halves = ChunkedRows::<FP16>::new(3);
        let mut bytes = ChunkedRows::<FP8Unit>::new(3);
        let owned: Vec<[f32; 3]> = (0..50).map(row).collect();
        let slice: Vec<&[f32]> =
            owned.iter().map(|r| r.as_slice()).collect();
        for r in &owned {
            fp32.push(r);
            halves.push(r);
            bytes.push(&[sign(r[0] as usize), r[1], r[2]]);
        }
        let all: [&dyn Rows; 4] = [&slice, &fp32, &halves, &bytes];
        for (i, rows) in all.into_iter().enumerate() {
            let mut batches = 0;
            let mut seen = 0;
            rows.batches_while(7, &mut |b| {
                batches += 1;
                seen += b.len();
                if batches == 3 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            assert_eq!((batches, seen), (3, 21), "rows {i}");
            let mut first = Vec::new();
            rows.for_each_batch(7, &mut |b| first.push(b[0][0]));
            let want: Vec<f32> = (0..8)
                .map(|k| {
                    if i == 3 {
                        sign(k * 7)
                    } else {
                        (k * 7) as f32
                    }
                })
                .collect();
            assert_eq!(first, want, "rows {i}");
        }
    }

    /// A converted batch's `f32`s shrink with the component held:
    /// 64 MiB of them at f32, 32 at halves, 16 at bytes.
    #[test]
    fn converted_batches_shrink_with_the_component() {
        // 4 MiB a row.
        let dim = 1 << 20;
        for (held, most) in
            [(Held::FP32, 16), (Held::FP16, 8), (Held::FP8Unit, 4)]
        {
            let mut largest = 0;
            let mut seen = 0;
            converted_batches(
                40,
                dim,
                held,
                usize::MAX,
                &mut |b| {
                    largest = largest.max(b.len());
                    seen += b.len();
                    ControlFlow::Continue(())
                },
                &mut |_, _| {},
            );
            assert_eq!((largest, seen), (most, 40), "{held:?}");
        }
    }

    /// A chunk holds the same bytes at every precision; f8unit rows
    /// read back across one.
    #[test]
    fn chunks_hold_the_same_bytes_at_every_precision() {
        let bytes = |rows: usize, c: usize| rows * c;
        assert_eq!(
            bytes(ChunkedRows::<FP32>::CHUNK_ROWS, 4),
            bytes(ChunkedRows::<FP8Unit>::CHUNK_ROWS, 1)
        );
        let chunk = ChunkedRows::<FP8Unit>::CHUNK_ROWS;
        assert_eq!(chunk, 16_384);
        // Values a byte holds exactly: 2b/255 - 1.
        let row = |i: usize| {
            let b = (i % 256) as f32;
            [2.0 * b / 255.0 - 1.0, 1.0, -1.0]
        };
        let mut bytes = ChunkedRows::<FP8Unit>::new(3);
        for i in 0..chunk + 9 {
            bytes.push(&row(i));
        }
        assert_eq!(bytes.chunks.len(), 2);
        let mut out = Vec::new();
        for i in [chunk - 1, chunk, chunk + 8] {
            bytes.read(i, &mut out);
            assert_eq!(out, row(i), "row {i}");
        }
    }

    #[test]
    fn halves_read_back_as_the_f32s_pushed() {
        let dim = 3;
        let chunk = ChunkedRows::<FP16>::CHUNK_ROWS;
        assert_eq!(chunk, 8192);
        let n = chunk + 7;
        // Values a half holds exactly.
        let row = |i: usize| [i as f32, -0.5, 2f32.powi(-20)];
        let mut halves = ChunkedRows::<FP16>::new(dim);
        for i in 0..n {
            halves.push(&row(i % 2048));
        }
        let mut out = Vec::new();
        halves.read(chunk + 3, &mut out);
        assert_eq!(out, row((chunk + 3) % 2048));
        for batch in [1, 1000, n + 1] {
            let mut seen = 0;
            halves.for_each_batch(batch, &mut |b| {
                assert!(b.len() <= batch);
                for v in b {
                    assert_eq!(*v, row(seen % 2048));
                    seen += 1;
                }
            });
            assert_eq!(seen, n, "batch {batch}");
        }
    }

    #[test]
    fn chunked_rows_read_back_what_was_pushed_across_chunks() {
        let dim = 3;
        let chunk = ChunkedRows::<FP32>::CHUNK_ROWS;
        let n = chunk * 2 + 5;
        let mut rows = ChunkedRows::new(dim);
        for i in 0..n {
            rows.push(&[i as f32, -(i as f32), 0.5]);
        }
        assert_eq!(rows.len(), n);
        assert_eq!(
            rows.row(chunk),
            &[chunk as f32, -(chunk as f32), 0.5]
        );
        let mut out = Vec::new();
        rows.read(n - 1, &mut out);
        assert_eq!(out, [(n - 1) as f32, -((n - 1) as f32), 0.5]);

        for batch in [1, 7, chunk, n + 1] {
            let mut seen = 0;
            rows.for_each_batch(batch, &mut |b| {
                for v in b {
                    assert_eq!(v[0], seen as f32);
                    seen += 1;
                }
                assert!(b.len() <= batch);
            });
            assert_eq!(seen, n, "batch {batch}");
        }
    }

    /// Every f8unit byte decodes to a value that encodes back to it,
    /// and a value in [-1, 1] lands within half a step (1/255).
    #[test]
    fn unit8_round_trips_and_rounds_to_the_nearest_step() {
        let all: Vec<FP8Unit> =
            (0..=255).map(FP8Unit::from_bits).collect();
        let mut values = vec![0f32; all.len()];
        FP8Unit::to_f32s(&all, &mut values);
        let mut back = vec![FP8Unit::ZERO; all.len()];
        FP8Unit::from_f32s(&values, &mut back);
        assert_eq!(back, all);
        assert_eq!((values[0], values[255]), (-1.0, 1.0));
        let xs: Vec<f32> =
            (0..=2000).map(|i| i as f32 / 1000.0 - 1.0).collect();
        let mut held = vec![FP8Unit::ZERO; xs.len()];
        FP8Unit::from_f32s(&xs, &mut held);
        let mut out = vec![0f32; xs.len()];
        FP8Unit::to_f32s(&held, &mut out);
        for (x, y) in xs.iter().zip(&out) {
            assert!(
                (x - y).abs() <= 1.0 / 255.0 + 1e-6,
                "{x} -> {y}"
            );
        }
    }

    /// The branch-free encode gives the bytes the explicit NaN check
    /// and clamp did, on every class of `f32`: random bit patterns
    /// (NaN, infinities, subnormals), [-1.1, 1.1], and each code's
    /// value and its neighbours.
    #[test]
    fn fp8unit_encode_saturates_as_the_clamp_did() {
        let clamped = |x: f32| {
            let scaled = f64::from((x + 1.0) * 0.5) * 255.0;
            if scaled.is_nan() {
                0
            } else {
                scaled.round_ties_even().clamp(0.0, 255.0) as u8
            }
        };
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 32
        };
        let mut xs: Vec<f32> = (0..1 << 20)
            .map(|_| f32::from_bits(next() as u32))
            .collect();
        xs.extend((0..1 << 20).map(|_| {
            (next() as u32 >> 8) as f32 / (1u32 << 24) as f32 * 2.2
                - 1.1
        }));
        for b in 0..=255u8 {
            let x = FP8Unit(b).decode();
            xs.extend([x, x.next_down(), x.next_up()]);
        }
        xs.extend([
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
        ]);
        for x in xs {
            assert_eq!(FP8Unit::encode(x).0, clamped(x), "{x:e}");
        }
    }

    /// The round trip's error against an arithmetic oracle: none for
    /// `f32`, the nearest half (ties to even, a subnormal's step
    /// below 2^-14) and the nearest of 255 steps over [-1, 1].
    #[test]
    fn round_trip_error_is_the_distance_to_the_nearest_value() {
        let half = |x: f64| {
            let e = x.abs().log2().floor().max(-14.0);
            let step = (e - 10.0).exp2();
            (x / step).round_ties_even() * step
        };
        let byte = |x: f64| {
            ((x + 1.0) * 127.5).round_ties_even() / 127.5 - 1.0
        };
        let mut rng = crate::engine::rng::SplitMix64::new(3);
        let mut scratch = RoundTrip::default();
        for _ in 0..200 {
            let x: Vec<f32> = (0..33)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .map(|x| x * x * x)
                .collect();
            let norm = x
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            let off = |f: &dyn Fn(f64) -> f64| {
                x.iter()
                    .map(|&v| {
                        (f(f64::from(v)) - f64::from(v)).powi(2)
                    })
                    .sum::<f64>()
                    .sqrt()
            };
            for (held, want) in [
                (Held::FP32, 0.0),
                (Held::FP16, off(&half)),
                (Held::FP8Unit, off(&byte)),
            ] {
                let (err, n) =
                    held.round_trip_error(&x, &mut scratch);
                // The decode is in `f32`: its rounding, absolute.
                assert!(
                    (err - want).abs() <= 1e-6 * want + 1e-6,
                    "{held:?}: {err} vs {want}"
                );
                assert!((n - norm).abs() <= 1e-12 * norm);
            }
        }
    }
}
