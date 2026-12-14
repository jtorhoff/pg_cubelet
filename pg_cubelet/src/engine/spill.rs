//! The build's vectors, in memory until they pass its memory budget,
//! then in a temporary file ([`Spool::spill`]): `dim` components per
//! row in row order, as the build holds them ([`Held`]: `f32`s,
//! halves or `f8unit` bytes), so row `r` starts at byte `r * dim *
//! component bytes`. `Drop` deletes the file; after an error,
//! Postgres does at transaction end. `temp_tablespaces` and
//! `temp_file_limit` apply: a write either stops is raised naming
//! what to change ([`guarded`]). Every form reads back the same
//! rows, so a spilled build writes the same bytes.

use std::{ops::ControlFlow, panic::AssertUnwindSafe};

use pgrx::{
    PgSqlErrorCode, PgTryBuilder, pg_sys, pg_sys::panic::CaughtError,
};

use super::kmeans;
use super::rows::{
    ChunkedRows, Component, FP16, Held, Rows, FP8Unit,
    converted_batches, gather,
};

/// `<stdio.h>`'s, 0 wherever Postgres runs; `pg_sys` lacks it.
const SEEK_SET: i32 = 0;

pub(crate) enum Spool {
    FP32(ChunkedRows),
    FP16(ChunkedRows<FP16>),
    FP8Unit(ChunkedRows<FP8Unit>),
    Spilled(SpilledRows),
}

impl Spool {
    pub(crate) fn new(
        dim: usize,
        held: Held,
    ) -> Self {
        match held {
            Held::FP32 => Spool::FP32(ChunkedRows::new(dim)),
            Held::FP16 => Spool::FP16(ChunkedRows::new(dim)),
            Held::FP8Unit => Spool::FP8Unit(ChunkedRows::new(dim)),
        }
    }

    fn held(&self) -> Held {
        match self {
            Spool::FP32(_) => Held::FP32,
            Spool::FP16(_) => Held::FP16,
            Spool::FP8Unit(_) => Held::FP8Unit,
            Spool::Spilled(rows) => rows.held(),
        }
    }

    /// Bytes a row's vector takes here.
    pub(crate) fn component_bytes(&self) -> usize {
        self.held().component_bytes()
    }

    pub(crate) fn push(
        &mut self,
        vector: &[f32],
    ) {
        match self {
            Spool::FP32(rows) => rows.push(vector),
            Spool::FP16(rows) => rows.push(vector),
            Spool::FP8Unit(rows) => rows.push(vector),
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
        !matches!(self, Spool::FP32(_))
    }

    /// `rows`' vectors in `rows`' order, for k-means: borrowed from
    /// memory, or copied out as held.
    pub(crate) fn sample_of(
        &self,
        rows: &[usize],
    ) -> Sample<'_> {
        let dim = self.dim();
        match self {
            Spool::FP32(m) => Sample::Borrowed(
                rows.iter().map(|&r| m.row(r)).collect(),
            ),
            Spool::FP16(m) => Sample::FP16 {
                values: m.gather_held(rows),
                dim,
            },
            Spool::FP8Unit(m) => Sample::FP8Unit {
                values: m.gather_held(rows),
                dim,
            },
            Spool::Spilled(file) => match file.held() {
                Held::FP32 => Sample::FP32 {
                    values: gather(self, rows),
                    dim,
                },
                Held::FP16 => Sample::FP16 {
                    values: file.gather_held(rows),
                    dim,
                },
                Held::FP8Unit => Sample::FP8Unit {
                    values: file.gather_held(rows),
                    dim,
                },
            },
        }
    }

    /// Moves the rows held so far to a temporary file, where later
    /// rows go too.
    pub(crate) fn spill(&mut self) {
        if self.is_spilled() {
            return;
        }
        let mut file = SpilledRows::create(self.dim(), self.held());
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
            Spool::FP32(rows) => rows.len(),
            Spool::FP16(rows) => rows.len(),
            Spool::FP8Unit(rows) => rows.len(),
            Spool::Spilled(rows) => rows.rows,
        }
    }

    fn dim(&self) -> usize {
        match self {
            Spool::FP32(rows) => rows.dim(),
            Spool::FP16(rows) => rows.dim(),
            Spool::FP8Unit(rows) => rows.dim(),
            Spool::Spilled(rows) => rows.dim,
        }
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
        match self {
            Spool::FP32(rows) => rows.read(row, out),
            Spool::FP16(rows) => rows.read(row, out),
            Spool::FP8Unit(rows) => rows.read(row, out),
            Spool::Spilled(rows) => rows.read(row, out),
        }
    }

    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    ) {
        match self {
            Spool::FP32(rows) => rows.batches_while(batch, f),
            Spool::FP16(rows) => rows.batches_while(batch, f),
            Spool::FP8Unit(rows) => rows.batches_while(batch, f),
            Spool::Spilled(rows) => rows.batches_while(batch, f),
        }
    }
}

/// The k-means sample [`Spool::sample_of`] gives.
pub(crate) enum Sample<'a> {
    Borrowed(Vec<&'a [f32]>),
    /// `f32`s read from the file, `dim` a row.
    FP32 {
        values: Vec<f32>,
        dim: usize,
    },
    /// Halves (a `halfvec`'s, or `precision = f16`'s), `dim` a row:
    /// half the bytes, converted a row at a time as k-means reads
    /// them.
    FP16 {
        values: Vec<FP16>,
        dim: usize,
    },
    /// `f8unit` bytes (`precision = f8unit`), `dim` a row: a quarter
    /// of the `f32`s', converted as the halves are.
    FP8Unit {
        values: Vec<FP8Unit>,
        dim: usize,
    },
}

impl kmeans::Sample for Sample<'_> {
    fn len(&self) -> usize {
        match self {
            Sample::Borrowed(rows) => rows.len(),
            Sample::FP32 { values, dim } => values.len() / dim,
            Sample::FP16 {
                values: halves,
                dim,
            } => halves.len() / dim,
            Sample::FP8Unit { values: bytes, dim } => {
                bytes.len() / dim
            }
        }
    }

    fn row<'a>(
        &'a self,
        i: usize,
        buf: &'a mut [f32],
    ) -> &'a [f32] {
        match self {
            Sample::Borrowed(rows) => rows[i],
            Sample::FP32 { values, dim } => {
                &values[i * dim..][..*dim]
            }
            Sample::FP16 {
                values: halves,
                dim,
            } => {
                FP16::to_f32s(&halves[i * dim..][..*dim], buf);
                buf
            }
            Sample::FP8Unit { values: bytes, dim } => {
                FP8Unit::to_f32s(&bytes[i * dim..][..*dim], buf);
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
    values: Values,
}

/// What a [`SpilledRows`] file holds ([`Held`]), with the scratch a
/// row is converted into on its way there: `dim` long, made once.
enum Values {
    FP32,
    FP16(Vec<FP16>),
    FP8Unit(Vec<FP8Unit>),
}

impl Values {
    fn new(
        held: Held,
        dim: usize,
    ) -> Values {
        match held {
            Held::FP32 => Values::FP32,
            Held::FP16 => Values::FP16(vec![FP16::default(); dim]),
            Held::FP8Unit => {
                Values::FP8Unit(vec![FP8Unit::ZERO; dim])
            }
        }
    }

    fn held(&self) -> Held {
        match self {
            Values::FP32 => Held::FP32,
            Values::FP16(_) => Held::FP16,
            Values::FP8Unit(_) => Held::FP8Unit,
        }
    }
}

impl SpilledRows {
    fn create(
        dim: usize,
        held: Held,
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
            values: Values::new(held, dim),
        }
    }

    fn held(&self) -> Held {
        self.values.held()
    }

    fn component_bytes(&self) -> usize {
        self.held().component_bytes()
    }

    fn push(
        &mut self,
        vector: &[f32],
    ) {
        debug_assert_eq!(vector.len(), self.dim);
        // After a read the position is mid-file. In the buffer, as
        // while writing, the seek moves nothing.
        self.seek(self.rows);
        let file = self.file;
        match &mut self.values {
            Values::FP32 => guarded(|| write(file, vector)),
            Values::FP16(halves) => {
                FP16::from_f32s(vector, halves);
                guarded(|| write(file, halves));
            }
            Values::FP8Unit(bytes) => {
                FP8Unit::from_f32s(vector, bytes);
                guarded(|| write(file, bytes));
            }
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
        // A stack scratch: a batch's halves or bytes would be a
        // hidden allocation of a half or a quarter of its `f32`s'
        // size.
        fn converted<C: Component + Plain>(
            file: *mut pg_sys::BufFile,
            out: &mut [f32],
        ) {
            let mut held = [C::default(); 4096];
            for part in out.chunks_mut(held.len()) {
                let held = &mut held[..part.len()];
                read_exact(file, held);
                C::to_f32s(held, part);
            }
        }
        match self.held() {
            Held::FP32 => read_exact(self.file, out),
            Held::FP16 => converted::<FP16>(self.file, out),
            Held::FP8Unit => converted::<FP8Unit>(self.file, out),
        }
    }

    /// `rows`' components as written, `dim` a row, in `rows`' order:
    /// read in file order. `C` is the file's ([`Held`]).
    fn gather_held<C: Component + Plain>(
        &self,
        rows: &[usize],
    ) -> Vec<C> {
        debug_assert_eq!(C::HELD, self.held());
        debug_assert_eq!(size_of::<C>(), self.component_bytes());
        let dim = self.dim;
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_unstable_by_key(|&i| rows[i]);
        let mut out = vec![C::default(); rows.len() * dim];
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

    fn batches_while(
        &self,
        batch: usize,
        f: &mut dyn FnMut(&[&[f32]]) -> ControlFlow<()>,
    ) {
        // `f` may push or read: seek to each batch's first row.
        converted_batches(
            self.rows,
            self.dim,
            self.held(),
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
// `repr(transparent)` over `u16`, every bit pattern a half.
impl Plain for FP16 {}
// `repr(transparent)` over `u8`, every byte a value.
impl Plain for FP8Unit {}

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
                    train(&Sample::FP16 {
                        values: halves.clone(),
                        dim
                    }),
                    train(&Sample::Borrowed(rows.clone())),
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
    }

    /// k-means on `precision = f8unit` bytes trains the centroids it
    /// trains on their `f32`s, at any parallelism.
    #[test]
    fn a_sample_of_f8_bytes_trains_as_its_f32s() {
        let (dim, n) = (24, 3_000);
        let mut rng = SplitMix64::new(7);
        // Every byte is a value in [-1, 1].
        let bytes: Vec<FP8Unit> = (0..n * dim)
            .map(|_| FP8Unit(rng.next_bounded(256) as u8))
            .collect();
        let mut values = vec![0f32; bytes.len()];
        FP8Unit::to_f32s(&bytes, &mut values);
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
                    train(&Sample::FP8Unit {
                        values: bytes.clone(),
                        dim
                    }),
                    train(&Sample::Borrowed(rows.clone())),
                    "{metric:?}, parallelism {parallelism}"
                );
            }
        }
    }
}
