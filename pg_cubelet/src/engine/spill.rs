//! The build's vectors, in memory until they pass its memory budget,
//! then in a temporary file ([`Spool::spill`]): `dim` native
//! components per row in row order, `f32`s or a `halfvec`'s halves,
//! so row `r` starts at byte `r * dim * component bytes`. `Drop`
//! deletes the file; after an error, Postgres does at transaction
//! end. `temp_tablespaces` and `temp_file_limit` apply: a write
//! either stops is raised naming what to change ([`guarded`]). Every
//! form reads back the same rows, so a spilled build writes the same
//! bytes.

use std::panic::AssertUnwindSafe;

use pgrx::{
    PgSqlErrorCode, PgTryBuilder, pg_sys, pg_sys::panic::CaughtError,
};

use super::kmeans;
use super::rows::{
    ChunkedRows, Component, Half, Rows, converted_batches, gather,
};

/// `<stdio.h>`'s, 0 wherever Postgres runs; `pg_sys` lacks it.
const SEEK_SET: i32 = 0;

pub(crate) enum Spool {
    Memory(ChunkedRows),
    Halves(ChunkedRows<Half>),
    Spilled(SpilledRows),
}

impl Spool {
    /// `half`: the rows are a `halfvec` column's, held as halves.
    pub(crate) fn new(
        dim: usize,
        half: bool,
    ) -> Self {
        if half {
            Spool::Halves(ChunkedRows::new(dim))
        } else {
            Spool::Memory(ChunkedRows::new(dim))
        }
    }

    /// Bytes a row's vector takes here.
    pub(crate) fn component_bytes(&self) -> usize {
        match self {
            Spool::Memory(_) => size_of::<f32>(),
            Spool::Halves(_) => size_of::<Half>(),
            Spool::Spilled(rows) => rows.component_bytes(),
        }
    }

    pub(crate) fn push(
        &mut self,
        vector: &[f32],
    ) {
        match self {
            Spool::Memory(rows) => rows.push(vector),
            Spool::Halves(rows) => rows.push(vector),
            Spool::Spilled(rows) => rows.push(vector),
        }
    }

    pub(crate) fn is_spilled(&self) -> bool {
        matches!(self, Spool::Spilled(_))
    }

    /// Whether [`Spool::sample_of`] copies rows out, at
    /// [`Spool::component_bytes`] a component, rather than borrowing
    /// them.
    pub(crate) fn copies_rows(&self) -> bool {
        !matches!(self, Spool::Memory(_))
    }

    /// `rows`' vectors in `rows`' order, for k-means: borrowed from
    /// memory, or copied out; a `halfvec`'s as halves.
    pub(crate) fn sample_of(
        &self,
        rows: &[usize],
    ) -> Sample<'_> {
        let dim = self.dim();
        match self {
            Spool::Memory(m) => Sample::Borrowed(
                rows.iter().map(|&r| m.row(r)).collect(),
            ),
            Spool::Halves(m) => Sample::Halves {
                halves: m.gather_held(rows),
                dim,
            },
            Spool::Spilled(file) if file.half => Sample::Halves {
                halves: file.gather_halves(rows),
                dim,
            },
            Spool::Spilled(_) => Sample::Copied {
                values: gather(self, rows),
                dim,
            },
        }
    }

    /// Moves the rows held so far to a temporary file, where later
    /// rows go too.
    pub(crate) fn spill(&mut self) {
        if self.is_spilled() {
            return;
        }
        let half = matches!(self, Spool::Halves(_));
        let mut file = SpilledRows::create(self.dim(), half);
        // The copy can be the whole budget: let a cancel in.
        self.for_each_batch(4096, &mut |batch| {
            for row in batch {
                file.push(row);
            }
            pgrx::prelude::check_for_interrupts();
        });
        *self = Spool::Spilled(file);
    }

    /// Writes out what the file still buffers, while a full disk or
    /// `temp_file_limit` is still raised as pg_cubelet's: before the
    /// first read, which would write it otherwise.
    pub(crate) fn flush(&self) {
        if let Spool::Spilled(rows) = self {
            rows.flush();
        }
    }
}

impl Rows for Spool {
    fn len(&self) -> usize {
        match self {
            Spool::Memory(rows) => rows.len(),
            Spool::Halves(rows) => rows.len(),
            Spool::Spilled(rows) => rows.rows,
        }
    }

    fn dim(&self) -> usize {
        match self {
            Spool::Memory(rows) => rows.dim(),
            Spool::Halves(rows) => rows.dim(),
            Spool::Spilled(rows) => rows.dim,
        }
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        match self {
            Spool::Memory(rows) => rows.read(row, out),
            Spool::Halves(rows) => rows.read(row, out),
            Spool::Spilled(rows) => rows.read(row, out),
        }
    }

    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        match self {
            Spool::Memory(rows) => rows.for_each_batch(batch, f),
            Spool::Halves(rows) => rows.for_each_batch(batch, f),
            Spool::Spilled(rows) => rows.for_each_batch(batch, f),
        }
    }
}

/// The k-means sample [`Spool::sample_of`] gives.
pub(crate) enum Sample<'a> {
    Borrowed(Vec<&'a [f32]>),
    /// `f32`s read from the file, `dim` a row.
    Copied {
        values: Vec<f32>,
        dim: usize,
    },
    /// A `halfvec`'s halves, `dim` a row: half the bytes, converted
    /// a row at a time as k-means reads them.
    Halves {
        halves: Vec<Half>,
        dim: usize,
    },
}

impl kmeans::Sample for Sample<'_> {
    fn len(&self) -> usize {
        match self {
            Sample::Borrowed(rows) => rows.len(),
            Sample::Copied { values, dim } => values.len() / dim,
            Sample::Halves { halves, dim } => halves.len() / dim,
        }
    }

    fn row<'a>(
        &'a self,
        i: usize,
        buf: &'a mut [f32],
    ) -> &'a [f32] {
        match self {
            Sample::Borrowed(rows) => rows[i],
            Sample::Copied { values, dim } => {
                &values[i * dim..][..*dim]
            }
            Sample::Halves { halves, dim } => {
                Half::to_f32s(&halves[i * dim..][..*dim], buf);
                buf
            }
        }
    }
}

/// Rows in a temporary file. Neither `Send` nor `Sync`: Postgres's
/// file calls are for the backend's own thread, and every method
/// moves the file's one position. Reads seek first and writes
/// append, so neither trusts where the last call left it.
pub(crate) struct SpilledRows {
    file: *mut pg_sys::BufFile,
    dim: usize,
    rows: usize,
    /// Halves, not `f32`s.
    half: bool,
    /// A row's halves on their way to the file.
    halves: Vec<u16>,
}

impl SpilledRows {
    fn create(
        dim: usize,
        half: bool,
    ) -> Self {
        debug_assert!(dim > 0);
        // SAFETY: a plain temporary file; `false`: deleted at
        // transaction end, by the abort too. It lives in the current
        // memory context and resource owner, the build's: `spill`
        // runs in the heap scan's callback, which switches neither.
        let file = unsafe { pg_sys::BufFileCreateTemp(false) };
        SpilledRows {
            file,
            dim,
            rows: 0,
            half,
            halves: Vec::new(),
        }
    }

    fn component_bytes(&self) -> usize {
        if self.half {
            size_of::<Half>()
        } else {
            size_of::<f32>()
        }
    }

    fn push(
        &mut self,
        vector: &[f32],
    ) {
        debug_assert_eq!(vector.len(), self.dim);
        // After a read the position is mid-file. In the buffer, as
        // while writing, the seek moves nothing.
        self.seek(self.rows);
        if self.half {
            self.halves.resize(self.dim, 0);
            Half::from_f32s(vector, &mut self.halves);
            guarded(|| write(self.file, &self.halves));
        } else {
            guarded(|| write(self.file, vector));
        }
        self.rows += 1;
    }

    fn flush(&self) {
        guarded(|| {
            // SAFETY: an open file (`create`). Any read writes out
            // the buffer first; this one reads nothing.
            let _ = unsafe {
                pg_sys::BufFileRead(
                    self.file,
                    std::ptr::null_mut(),
                    0,
                )
            };
        });
    }

    /// Places the next read at `row`.
    fn seek(
        &self,
        row: usize,
    ) {
        let at = row * self.dim * self.component_bytes();
        // SAFETY: an open file (`create`). File 0 with the whole
        // offset: `BufFileSeek` carries it into later segments.
        let failed = unsafe {
            pg_sys::BufFileSeek(
                self.file,
                0,
                at as pg_sys::pgoff_t,
                SEEK_SET,
            ) != 0
        };
        if failed {
            // internal: `row` is below `rows`, all written.
            pgrx::error!(
                "pg_cubelet: cannot seek the build's temporary file \
                 to row {row} of {}",
                self.rows
            );
        }
    }

    /// Fills `out` with the next `out.len() / dim` rows.
    fn read_next(
        &self,
        out: &mut [f32],
    ) {
        if self.half {
            // A stack scratch: a batch's halves would be a hidden
            // allocation of up to half its `f32`s.
            let mut halves = [0; 4096];
            for part in out.chunks_mut(halves.len()) {
                let halves = &mut halves[..part.len()];
                read_exact(self.file, halves);
                Half::to_f32s(halves, part);
            }
        } else {
            read_exact(self.file, out);
        }
    }

    /// `rows`' halves as written, `dim` a row, in `rows`' order: read
    /// in file order.
    fn gather_halves(
        &self,
        rows: &[usize],
    ) -> Vec<Half> {
        debug_assert!(self.half);
        let dim = self.dim;
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_unstable_by_key(|&i| rows[i]);
        let mut out = vec![0; rows.len() * dim];
        for i in order {
            debug_assert!(rows[i] < self.rows);
            self.seek(rows[i]);
            read_exact(self.file, &mut out[i * dim..][..dim]);
        }
        out
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        debug_assert!(row < self.rows, "row {row} of {}", self.rows);
        out.clear();
        out.resize(self.dim, 0.0);
        self.seek(row);
        self.read_next(out);
    }

    fn for_each_batch(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]),
    ) {
        // `f` may push or read: seek to each batch's first row.
        converted_batches(
            self.rows,
            self.dim,
            batch,
            f,
            &mut |first, out| {
                self.seek(first);
                self.read_next(out);
            },
        );
    }
}

/// A number every bit pattern of its size is one of.
trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for u16 {}

/// Appends `values`' bytes to `file`.
fn write<T: Plain>(
    file: *mut pg_sys::BufFile,
    values: &[T],
) {
    // SAFETY: an open file (`SpilledRows::create`); the bytes are
    // `values`' own. A write that fails raises.
    unsafe {
        pg_sys::BufFileWrite(
            file,
            values.as_ptr().cast(),
            size_of_val(values),
        );
    }
}

/// Fills `out` from `file`'s next bytes.
fn read_exact<T: Plain>(
    file: *mut pg_sys::BufFile,
    out: &mut [T],
) {
    // SAFETY: an open file (`SpilledRows::create`); `out`'s own
    // bytes, which any bytes make a `T` of (`Plain`). A short read
    // raises.
    unsafe {
        pg_sys::BufFileReadExact(
            file,
            out.as_mut_ptr().cast(),
            size_of_val(out),
        );
    }
}

/// Runs `write`, a write to the build's file. The ERROR a full disk
/// (53100) or `temp_file_limit` (53400) raises there comes out with
/// its code and detail and a hint naming what to change; any other
/// passes unchanged.
fn guarded(write: impl FnOnce()) {
    PgTryBuilder::new(AssertUnwindSafe(write))
        .catch_when(PgSqlErrorCode::ERRCODE_DISK_FULL, spill_stopped)
        .catch_when(
            PgSqlErrorCode::ERRCODE_CONFIGURATION_LIMIT_EXCEEDED,
            spill_stopped,
        )
        .execute();
}

fn spill_stopped(caught: CaughtError) {
    let report = match &caught {
        CaughtError::PostgresError(e)
        | CaughtError::ErrorReport(e)
        | CaughtError::RustPanic { ereport: e, .. } => e,
    };
    let code = report.sql_error_code();
    let hint = if code == PgSqlErrorCode::ERRCODE_DISK_FULL {
        "free disk space, or SET temp_tablespaces to a tablespace on \
         a larger disk; then run the CREATE INDEX or REINDEX again"
    } else {
        "SET temp_file_limit = -1 (superuser), or to more than the \
         file needs (4 x dimensions bytes a row, 2 for halfvec); \
         then run the CREATE INDEX or REINDEX again"
    };
    let mut error = crate::errors::SqlError::new(
        code,
        format!(
            "pg_cubelet: the build's temporary file of vectors \
             stopped: {}",
            report.message()
        ),
    )
    .hint(hint);
    error.detail = report.detail().map(str::to_string);
    error.raise()
}

impl Drop for SpilledRows {
    fn drop(&mut self) {
        // Unwinding from an error: the abort closes the file.
        if std::thread::panicking() {
            return;
        }
        // SAFETY: made by `create`, closed once.
        unsafe { pg_sys::BufFileClose(self.file) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        kmeans::{KMeans, draw_sample},
        metric::Metric,
        rng::SplitMix64,
    };

    /// k-means on a `halfvec`'s halves trains the centroids it
    /// trains on their `f32`s, at any parallelism.
    #[test]
    fn a_sample_of_halves_trains_as_its_f32s() {
        let (dim, n) = (24, 3_000);
        let mut rng = SplitMix64::new(7);
        // Halves below 2 in magnitude, either sign: finite, some
        // subnormal.
        let halves: Vec<Half> = (0..n * dim)
            .map(|_| {
                let sign = if rng.next_bounded(2) == 1 {
                    0x8000
                } else {
                    0
                };
                rng.next_bounded(0x4000) as u16 | sign
            })
            .collect();
        let mut values = vec![0f32; halves.len()];
        Half::to_f32s(&halves, &mut values);
        let rows: Vec<&[f32]> = values.chunks_exact(dim).collect();
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for parallelism in [0, 4] {
                let train = |sample: &Sample<'_>| {
                    let (_, rng) = draw_sample(n, 11);
                    KMeans::train_sample(
                        sample,
                        dim,
                        40,
                        metric,
                        rng,
                        parallelism,
                    )
                    .centroids
                };
                assert_eq!(
                    train(&Sample::Halves {
                        halves: halves.clone(),
                        dim
                    }),
                    train(&Sample::Borrowed(rows.clone())),
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
    }
}
