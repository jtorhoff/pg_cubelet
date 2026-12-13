//! The build's vectors by row number, so k-means, assignment and
//! calibration need not hold them all. A `halfvec` column's rows are
//! held as halves ([`Half`]): what they read back as `f32`s is what
//! the column holds.

#![forbid(unsafe_code)]

pub(crate) trait Rows {
    fn len(&self) -> usize;

    fn dim(&self) -> usize;

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    );

    /// Consecutive batches of at most `batch` rows, in row order.
    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    );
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

    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        for chunk in self.chunks(batch.max(1)) {
            f(chunk);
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

/// Bytes of `f32`s a batch of rows held in another form is made into
/// at once: a batch may hold fewer rows than asked.
const CONVERTED_BATCH_BYTES: usize = 64 << 20;

/// [`Rows::for_each_batch`] for `rows` rows held in another form:
/// `fill(first, out)` writes rows `first..` into `out` as `f32`s,
/// `dim` a row, first to last.
pub(crate) fn converted_batches(
    rows: usize,
    dim: usize,
    batch: usize,
    f: &mut dyn FnMut(&[&[f32]]),
    fill: &mut dyn FnMut(usize, &mut [f32]),
) {
    if rows == 0 {
        return;
    }
    let row_bytes = dim * size_of::<f32>();
    let batch = batch
        .min(CONVERTED_BATCH_BYTES / row_bytes)
        .min(rows)
        .max(1);
    let mut buf = vec![0.0f32; batch * dim];
    let mut done = 0;
    while done < rows {
        let n = batch.min(rows - done);
        let out = &mut buf[..n * dim];
        fill(done, out);
        let refs: Vec<&[f32]> = out.chunks_exact(dim).collect();
        f(&refs);
        done += n;
    }
}

/// How the build holds one component: a row at a time, into and
/// out of `f32`s.
pub(crate) trait Component: Copy + Default {
    /// `xs` into `out`, which holds as many.
    fn from_f32s(
        xs: &[f32],
        out: &mut [Self],
    );

    /// `held` into `out`, which holds as many.
    fn to_f32s(
        held: &[Self],
        out: &mut [f32],
    );
}

impl Component for f32 {
    fn from_f32s(
        xs: &[f32],
        out: &mut [Self],
    ) {
        out.copy_from_slice(xs);
    }

    fn to_f32s(
        held: &[Self],
        out: &mut [f32],
    ) {
        out.copy_from_slice(held);
    }
}

/// A `halfvec` component's binary16 bits, half an `f32`'s bytes.
pub(crate) type Half = u16;

impl Component for Half {
    /// Each of `xs` came from a half
    /// ([`crate::vector::f32_to_halves`]).
    fn from_f32s(
        xs: &[f32],
        out: &mut [Self],
    ) {
        crate::vector::f32_to_halves(xs, out);
    }

    fn to_f32s(
        held: &[Self],
        out: &mut [f32],
    ) {
        crate::vector::u16s_to_f32(held, out);
    }
}

/// Rows in fixed-size chunks: growing copies at most the first
/// chunk, unlike one `Vec`.
pub(crate) struct ChunkedRows<C = f32> {
    dim: usize,
    rows: usize,
    chunks: Vec<Vec<C>>,
}

const CHUNK_ROWS: usize = 4096;

impl<C: Component> ChunkedRows<C> {
    pub(crate) fn new(dim: usize) -> Self {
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
        if self.rows.is_multiple_of(CHUNK_ROWS) {
            // The first chunk grows as rows come, so a small table
            // reserves no full chunk; later ones are reserved whole.
            self.chunks.push(if self.rows == 0 {
                Vec::new()
            } else {
                Vec::with_capacity(CHUNK_ROWS * self.dim)
            });
        }
        let chunk =
            self.chunks.last_mut().expect("a chunk was just pushed");
        let at = chunk.len();
        chunk.resize(at + self.dim, C::default());
        C::from_f32s(vector, &mut chunk[at..]);
        self.rows += 1;
    }

    fn held(
        &self,
        row: usize,
    ) -> &[C] {
        let at = (row % CHUNK_ROWS) * self.dim;
        &self.chunks[row / CHUNK_ROWS][at..at + self.dim]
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

impl Rows for ChunkedRows<Half> {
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
        Half::to_f32s(self.held(row), out);
    }

    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        converted_batches(
            self.rows,
            self.dim,
            batch,
            f,
            &mut |first, out| {
                for (i, row) in
                    out.chunks_exact_mut(self.dim).enumerate()
                {
                    Half::to_f32s(self.held(first + i), row);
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

    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        let batch = batch.max(1);
        let mut refs: Vec<&[f32]> =
            Vec::with_capacity(batch.min(self.rows));
        for row in 0..self.rows {
            refs.push(self.row(row));
            if refs.len() == batch {
                f(&refs);
                refs.clear();
            }
        }
        if !refs.is_empty() {
            f(&refs);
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

    #[test]
    fn halves_read_back_as_the_f32s_pushed() {
        let dim = 3;
        let n = CHUNK_ROWS + 7;
        // Values a half holds exactly.
        let row = |i: usize| [i as f32, -0.5, 2f32.powi(-20)];
        let mut halves = ChunkedRows::<Half>::new(dim);
        for i in 0..n {
            halves.push(&row(i % 2048));
        }
        let mut out = Vec::new();
        halves.read(CHUNK_ROWS + 3, &mut out);
        assert_eq!(out, row((CHUNK_ROWS + 3) % 2048));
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
        let n = CHUNK_ROWS * 2 + 5;
        let mut rows = ChunkedRows::new(dim);
        for i in 0..n {
            rows.push(&[i as f32, -(i as f32), 0.5]);
        }
        assert_eq!(rows.len(), n);
        assert_eq!(
            rows.row(CHUNK_ROWS),
            &[CHUNK_ROWS as f32, -(CHUNK_ROWS as f32), 0.5]
        );
        let mut out = Vec::new();
        rows.read(n - 1, &mut out);
        assert_eq!(out, [(n - 1) as f32, -((n - 1) as f32), 0.5]);

        for batch in [1, 7, CHUNK_ROWS, n + 1] {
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
}
