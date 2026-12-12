//! The build's vectors, in memory until they pass its memory budget,
//! then in a temporary file ([`Spool::spill`]): `dim` native `f32`s
//! per row in row order, so row `r` starts at byte `r * dim * 4`.
//! Postgres deletes the file at transaction end, an error's
//! included; `temp_tablespaces` and `temp_file_limit` apply. Both
//! forms read back the same rows, so a spilled build writes the
//! same bytes.

use pgrx::pg_sys;

use super::rows::{ChunkedRows, Rows, gather};

/// Bytes a spilled batch reads at once: a batch of
/// [`Rows::for_each_batch`] may hold fewer rows than asked.
const SPILL_BATCH_BYTES: usize = 64 << 20;

/// `<stdio.h>`'s, 0 wherever Postgres runs; `pg_sys` lacks it.
const SEEK_SET: i32 = 0;

pub(crate) enum Spool {
    Memory(ChunkedRows),
    Spilled(SpilledRows),
}

impl Spool {
    pub(crate) fn new(dim: usize) -> Self {
        Spool::Memory(ChunkedRows::new(dim))
    }

    pub(crate) fn push(
        &mut self,
        vector: &[f32],
    ) {
        match self {
            Spool::Memory(rows) => rows.push(vector),
            Spool::Spilled(rows) => rows.push(vector),
        }
    }

    pub(crate) fn is_spilled(&self) -> bool {
        matches!(self, Spool::Spilled(_))
    }

    /// `rows`' vectors in `rows`' order: borrowed from memory, or
    /// read from the file into `held`.
    pub(crate) fn rows_of<'a>(
        &'a self,
        rows: &[usize],
        held: &'a mut Vec<f32>,
    ) -> Vec<&'a [f32]> {
        match self {
            Spool::Memory(m) => {
                rows.iter().map(|&r| m.row(r)).collect()
            }
            Spool::Spilled(_) => {
                *held = gather(self, rows);
                held.chunks_exact(self.dim()).collect()
            }
        }
    }

    /// Moves the rows held so far to a temporary file, where later
    /// rows go too.
    pub(crate) fn spill(&mut self) {
        let Spool::Memory(held) = self else {
            return;
        };
        let mut file = SpilledRows::create(held.dim());
        // The copy can be the whole budget: let a cancel in.
        held.for_each_batch(4096, &mut |batch| {
            for row in batch {
                file.push(row);
            }
            pgrx::prelude::check_for_interrupts();
        });
        *self = Spool::Spilled(file);
    }
}

impl Rows for Spool {
    fn len(&self) -> usize {
        match self {
            Spool::Memory(rows) => rows.len(),
            Spool::Spilled(rows) => rows.rows,
        }
    }

    fn dim(&self) -> usize {
        match self {
            Spool::Memory(rows) => rows.dim(),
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
            Spool::Spilled(rows) => rows.for_each_batch(batch, f),
        }
    }
}

/// Rows in a temporary file. Not `Send`: Postgres's file calls are
/// for the backend's own thread.
pub(crate) struct SpilledRows {
    file: *mut pg_sys::BufFile,
    dim: usize,
    rows: usize,
}

impl SpilledRows {
    fn create(dim: usize) -> Self {
        // SAFETY: a plain temporary file; `false`: deleted at
        // transaction end, by the abort too.
        let file = unsafe { pg_sys::BufFileCreateTemp(false) };
        SpilledRows { file, dim, rows: 0 }
    }

    fn push(
        &mut self,
        vector: &[f32],
    ) {
        debug_assert_eq!(vector.len(), self.dim);
        // SAFETY: an open file (`create`); the bytes are `vector`'s.
        // A write that fails raises.
        unsafe {
            pg_sys::BufFileWrite(
                self.file,
                vector.as_ptr().cast(),
                size_of_val(vector),
            );
        }
        self.rows += 1;
    }

    /// Places the next read at `row`.
    fn seek(
        &self,
        row: usize,
    ) {
        let at = row * self.dim * size_of::<f32>();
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
        // SAFETY: an open file (`create`) and `out`'s own bytes; a
        // short read raises.
        unsafe {
            pg_sys::BufFileReadExact(
                self.file,
                out.as_mut_ptr().cast(),
                size_of_val(out),
            );
        }
    }

    fn read(
        &self,
        row: usize,
        out: &mut Vec<f32>,
    ) {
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
        if self.rows == 0 {
            return;
        }
        let row_bytes = self.dim * size_of::<f32>();
        let batch = batch
            .min(SPILL_BATCH_BYTES / row_bytes)
            .min(self.rows)
            .max(1);
        let mut buf = vec![0.0f32; batch * self.dim];
        self.seek(0);
        let mut done = 0;
        while done < self.rows {
            let n = batch.min(self.rows - done);
            let rows = &mut buf[..n * self.dim];
            self.read_next(rows);
            let refs: Vec<&[f32]> =
                rows.chunks_exact(self.dim).collect();
            f(&refs);
            done += n;
        }
    }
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
