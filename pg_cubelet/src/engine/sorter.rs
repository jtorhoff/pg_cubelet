//! The build's external sorts, on Postgres's `tuplesort`: sorted in
//! memory up to the memory given, in runs on temporary files past it
//! (`temp_tablespaces`, `temp_file_limit` apply), deleted at the end
//! or the abort. [`Records`] sorts index records by (list, TID) for
//! the page writer; [`Values`] sorts a filtered index's values;
//! [`SampleRows`] sorts the k-means sample past its first batch by
//! place, for the batches after; [`Bytes`] sorts fixed-length
//! records, a split's copy cleanup's.

use std::{borrow::Cow, panic::AssertUnwindSafe, thread};

use pgrx::{
    PgSqlErrorCode, PgTryBuilder, pg_sys, pg_sys::panic::CaughtError,
};

use super::pages::ListRecord;
use super::rows::{Held, Sample};

/// A `tuplesort` datum sort, ended on drop: datums are put, then
/// sorted once, then read.
struct Sort {
    state: *mut pg_sys::Tuplesortstate,
    /// Whether [`finish`](Self::finish) ran: `tuplesort_getdatum`
    /// before it, or a put after it, is undefined.
    sorted: bool,
}

impl Sort {
    /// Sorts datums of `type_oid` by operator `less` in `memory`
    /// bytes.
    fn new(
        type_oid: pg_sys::Oid,
        less: u32,
        memory: u64,
    ) -> Sort {
        let kb = (memory / 1024).clamp(64, i32::MAX as u64) as i32;
        // SAFETY: a plain datum sort; its memory is in the current
        // context and its files with the current resource owner, the
        // build's, until `Drop`.
        let state = unsafe {
            pg_sys::tuplesort_begin_datum(
                type_oid,
                pg_sys::Oid::from(less),
                pg_sys::InvalidOid,
                false,
                kb,
                std::ptr::null_mut(),
                pg_sys::TUPLESORT_NONE as i32,
            )
        };

        Sort {
            state,
            sorted: false,
        }
    }

    /// Copies `datum` in (`tuplesort_putdatum` copies a varlena).
    fn put(
        &mut self,
        datum: pg_sys::Datum,
    ) {
        assert!(!self.sorted, "pg_cubelet: a put after the sort");

        // SAFETY: a live, unsorted sort of `datum`'s type.
        unsafe {
            pg_sys::tuplesort_putdatum(self.state, datum, false)
        }
    }

    /// Sorts what was put; merging may write runs.
    fn finish(&mut self) {
        assert!(!self.sorted, "pg_cubelet: a sort sorted twice");
        let state = self.state;
        // SAFETY: a live sort, finished once.
        guarded(|| unsafe { pg_sys::tuplesort_performsort(state) });
        self.sorted = true;
    }

    /// The next datum, `None` at the end; a varlena is the sort's
    /// memory until the next call. Not `guarded`: without random
    /// access the last merge runs as it is read and writes nothing,
    /// so only a failed read of a run can stop it, which Postgres
    /// reports as such.
    fn next(&mut self) -> Option<pg_sys::Datum> {
        assert!(self.sorted, "pg_cubelet: a read before the sort");
        let mut datum = pg_sys::Datum::from(0);
        let mut null = false;
        // SAFETY: a sort `finish`ed; `copy = false` hands out its
        // memory, which the caller gives up before the next call.
        let found = unsafe {
            pg_sys::tuplesort_getdatum(
                self.state,
                true,
                false,
                &mut datum,
                &mut null,
                std::ptr::null_mut(),
            )
        };

        found.then_some(datum)
    }

    /// The kB on disk, if the sort spilled.
    fn on_disk(&self) -> Option<i64> {
        assert!(
            self.sorted,
            "pg_cubelet: sort stats before the sort"
        );
        let mut stats = pg_sys::TuplesortInstrumentation::default();
        // SAFETY: a live sort; the stats are written into `stats`.
        unsafe {
            pg_sys::tuplesort_get_stats(self.state, &mut stats)
        };

        (stats.spaceType
            == pg_sys::TuplesortSpaceType::SORT_SPACE_TYPE_DISK)
            .then_some(stats.spaceUsed)
    }
}

impl Drop for Sort {
    fn drop(&mut self) {
        // An error's abort frees the sort with its context and
        // resource owner; a panic unwinding into one is the same.
        if !thread::panicking() {
            // SAFETY: a live sort, ended once.
            unsafe { pg_sys::tuplesort_end(self.state) }
        }
    }
}

/// A varlena's 4-byte header.
const HEADER: usize = 4;

/// Bytes of a record's key and scalars after the varlena header:
/// list, TID block, TID offset, `rnorm`, `dot`, `rc`.
const FIXED_BYTES: usize = 4 + 4 + 2 + 3 * 4;

/// A filter value and its null flag.
const FILTER_BYTES: usize = 8 + 1;

/// `record` of `list` into `out`, `record_bytes` long: the key big-
/// endian (bytea's `<` is byte order, so records sort by list, then
/// TID: unique, a total order), then the rest.
fn encode(
    list: u32,
    record: &ListRecord<'_>,
    has_filter: bool,
    out: &mut [u8],
) {
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        out[at..at + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
    };
    put(&list.to_be_bytes());
    put(&record.tid.0.to_be_bytes());
    put(&record.tid.1.to_be_bytes());
    put(&record.rnorm.to_le_bytes());
    put(&record.dot.to_le_bytes());
    put(&record.rc.to_le_bytes());
    put(&record.code);

    if has_filter {
        put(&record.fval.to_le_bytes());
        put(&[u8::from(record.fnull)]);
    }
}

/// [`encode`]'s inverse: the list and the record, borrowing `bytes`.
fn decode(
    bytes: &[u8],
    code_bytes: usize,
    has_filter: bool,
) -> (u32, ListRecord<'_>) {
    let u32_at = |i: usize| {
        u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap())
    };
    let f32_at = |i: usize| {
        f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
    };
    let offset = u16::from_be_bytes([bytes[8], bytes[9]]);
    let code = &bytes[FIXED_BYTES..FIXED_BYTES + code_bytes];
    let (fval, fnull) = if has_filter {
        let at = FIXED_BYTES + code_bytes;
        let fval =
            i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        (fval, bytes[at + 8] != 0)
    } else {
        (0, false)
    };
    let record = ListRecord {
        code: Cow::Borrowed(code),
        rnorm: f32_at(10),
        dot: f32_at(14),
        rc: f32_at(18),
        tid: (u32_at(4), offset),
        fval,
        fnull,
    };

    (u32_at(0), record)
}

/// Index records sorted by (list, TID), for the page writer.
pub(crate) struct Records {
    sort: Sort,
    code_bytes: usize,
    has_filter: bool,
    /// One datum; `u32`s for the varlena header's alignment.
    buf: Vec<u32>,
    /// The datum's bytes, header included.
    len: usize,
    /// Records put.
    count: u64,
}

impl Records {
    pub(crate) fn new(
        code_bytes: usize,
        has_filter: bool,
        memory: u64,
    ) -> Records {
        let len = HEADER
            + FIXED_BYTES
            + code_bytes
            + if has_filter {
                FILTER_BYTES
            } else {
                0
            };

        Records {
            sort: Sort::new(
                pg_sys::BYTEAOID,
                pg_sys::ByteaLessOperator,
                memory,
            ),
            code_bytes,
            has_filter,
            buf: vec![0; len.div_ceil(4)],
            len,
            count: 0,
        }
    }

    /// Puts each `(list, record)` in.
    pub(crate) fn put<'r>(
        &mut self,
        records: impl Iterator<Item = (u32, ListRecord<'r>)>,
    ) {
        guarded(|| {
            for (list, record) in records {
                assert_eq!(
                    record.code.len(),
                    self.code_bytes,
                    "pg_cubelet: a record's code length"
                );
                let n = self.buf.len() * size_of::<u32>();
                // SAFETY: `u32`s seen as their own bytes.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.buf.as_mut_ptr().cast::<u8>(),
                        n,
                    )
                };
                encode(
                    list,
                    &record,
                    self.has_filter,
                    &mut bytes[HEADER..self.len],
                );
                let ptr =
                    self.buf.as_mut_ptr().cast::<pg_sys::varlena>();
                // SAFETY: `buf` holds `len` bytes, 4-aligned: a
                // varlena of a 4-byte header and its data.
                unsafe {
                    pg_sys::SET_VARSIZE!(ptr, self.len as i32);
                }
                self.sort.put(pg_sys::Datum::from(ptr));
                self.count += 1;
            }
        });
    }

    /// Sorts what was put.
    pub(crate) fn finish(&mut self) {
        self.sort.finish();
    }

    /// Records put.
    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// After [`finish`](Self::finish): the kB on disk, if the sort
    /// spilled.
    pub(crate) fn on_disk(&self) -> Option<i64> {
        self.sort.on_disk()
    }

    /// The next record and its list, in (list, TID) order; its code
    /// borrows the sort's memory until the next call.
    pub(crate) fn next(&mut self) -> Option<(u32, ListRecord<'_>)> {
        let datum = self.sort.next()?;
        let data = self.len - HEADER;
        // SAFETY: a datum `put` made: a 4-byte header, then `data`
        // bytes, alive until the next call, which `&mut self`
        // orders after this borrow.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                datum.cast_mut_ptr::<u8>().add(HEADER),
                data,
            )
        };

        Some(decode(bytes, self.code_bytes, self.has_filter))
    }
}

/// The k-means sample's rows past its first batch, by place: read
/// back in the order drawn, so each batch is any rows of the table
/// (`kmeans::draw_sample`), not a stretch of it.
pub(crate) struct SampleRows {
    sort: Sort,
    /// How each row is held.
    held: Held,
    /// One datum; `u32`s for the varlena header's alignment.
    buf: Vec<u32>,
    /// The datum's bytes, header included.
    len: usize,
    /// The place last read.
    last: Option<u32>,
}

/// A row's place, the sort's key.
const PLACE_BYTES: usize = 4;

impl SampleRows {
    /// Of rows of `dim` dimensions, each held as `held`.
    pub(crate) fn new(
        held: Held,
        dim: usize,
        memory: u64,
    ) -> SampleRows {
        let len = HEADER + PLACE_BYTES + held.row_bytes(dim);

        SampleRows {
            held,
            sort: Sort::new(
                pg_sys::BYTEAOID,
                pg_sys::ByteaLessOperator,
                memory,
            ),
            buf: vec![0; len.div_ceil(4)],
            len,
            last: None,
        }
    }

    /// Bytes of a row.
    fn row_bytes(&self) -> usize {
        self.len - HEADER - PLACE_BYTES
    }

    /// Puts the row at `place` in: the one row of `row`, held as
    /// the rows are, which their length alone does not tell.
    pub(crate) fn put(
        &mut self,
        place: u32,
        row: &Sample,
    ) {
        assert_eq!(
            row.held(),
            self.held,
            "pg_cubelet: a spilled row's form"
        );
        // Big-endian: bytea's `<` is byte order.
        let mut datum = place.to_be_bytes().to_vec();
        row.write_row(0, &mut datum);
        assert_eq!(
            datum.len(),
            self.len - HEADER,
            "pg_cubelet: a sample row's length"
        );
        guarded(|| {
            let n = self.buf.len() * size_of::<u32>();
            // SAFETY: `u32`s seen as their own bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    self.buf.as_mut_ptr().cast::<u8>(),
                    n,
                )
            };
            bytes[HEADER..self.len].copy_from_slice(&datum);
            let ptr = self.buf.as_mut_ptr().cast::<pg_sys::varlena>();
            // SAFETY: `buf` holds `len` bytes, 4-aligned: a
            // varlena of a 4-byte header and its data.
            unsafe {
                pg_sys::SET_VARSIZE!(ptr, self.len as i32);
            }
            self.sort.put(pg_sys::Datum::from(ptr));
        });
    }

    /// Sorts what was put.
    pub(crate) fn finish(&mut self) {
        self.sort.finish();
    }

    /// Reads the next row, in place order, into `batch`'s row
    /// `at`; `false` after the last. `batch` holds its rows as
    /// these are held.
    pub(crate) fn next_into(
        &mut self,
        batch: &mut Sample,
        at: usize,
    ) -> bool {
        assert_eq!(
            batch.held(),
            self.held,
            "pg_cubelet: a spilled row's form"
        );
        let Some(datum) = self.sort.next() else {
            return false;
        };
        // SAFETY: a datum `put` made: a 4-byte header, the place,
        // then the row's bytes, alive until the next call, which
        // `&mut self` orders after this borrow.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                datum.cast_mut_ptr::<u8>().add(HEADER),
                PLACE_BYTES + self.row_bytes(),
            )
        };
        let (place, row) = bytes.split_at(PLACE_BYTES);
        let place = u32::from_be_bytes(place.try_into().unwrap());
        // internal: a place is put once, and the sort orders them.
        assert!(
            self.last.is_none_or(|last| last < place),
            "pg_cubelet: sample row {place} read out of place"
        );
        self.last = Some(place);
        batch.read_row(at, row);

        true
    }
}

/// Records of `len` bytes sorted by their bytes (bytea's order): a
/// key big-endian first sorts by it. For a split's copy cleanup
/// (`engine::split`), whose records outgrow `maintenance_work_mem`.
pub(crate) struct Bytes {
    sort: Sort,
    /// One datum; `u32`s for the varlena header's alignment.
    buf: Vec<u32>,
    /// The record's bytes, header excluded.
    len: usize,
}

impl Bytes {
    pub(crate) fn new(
        len: usize,
        memory: u64,
    ) -> Bytes {
        Bytes {
            sort: Sort::new(
                pg_sys::BYTEAOID,
                pg_sys::ByteaLessOperator,
                memory,
            ),
            buf: vec![0; (HEADER + len).div_ceil(4)],
            len,
        }
    }

    /// Puts `record`, `len` bytes, in.
    pub(crate) fn put(
        &mut self,
        record: &[u8],
    ) {
        assert_eq!(
            record.len(),
            self.len,
            "pg_cubelet: record length"
        );
        let n = self.buf.len() * size_of::<u32>();
        // SAFETY: `u32`s seen as their own bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().cast::<u8>(),
                n,
            )
        };
        bytes[HEADER..HEADER + self.len].copy_from_slice(record);
        let ptr = self.buf.as_mut_ptr().cast::<pg_sys::varlena>();
        // SAFETY: `buf` holds the header and `len` bytes, 4-aligned:
        // a varlena of a 4-byte header and its data.
        unsafe {
            pg_sys::SET_VARSIZE!(ptr, (HEADER + self.len) as i32);
        }
        let datum = pg_sys::Datum::from(ptr);
        guarded(|| self.sort.put(datum));
    }

    pub(crate) fn finish(&mut self) {
        self.sort.finish();
    }

    /// The next record, in byte order; it borrows the sort's memory
    /// until the next call.
    pub(crate) fn next(&mut self) -> Option<&[u8]> {
        let datum = self.sort.next()?;
        // SAFETY: a datum `put` made: a 4-byte header, then `len`
        // bytes, alive until the next call, which `&mut self`
        // orders after this borrow.
        Some(unsafe {
            std::slice::from_raw_parts(
                datum.cast_mut_ptr::<u8>().add(HEADER),
                self.len,
            )
        })
    }
}

/// A filtered index's filter values, ascending.
pub(crate) struct Values(Sort);

impl Values {
    pub(crate) fn new(memory: u64) -> Values {
        Values(Sort::new(
            pg_sys::INT8OID,
            pg_sys::Int8LessOperator,
            memory,
        ))
    }

    pub(crate) fn put(
        &mut self,
        values: impl Iterator<Item = i64>,
    ) {
        guarded(|| {
            for v in values {
                self.0.put(pg_sys::Datum::from(v));
            }
        });
    }

    pub(crate) fn finish(&mut self) {
        self.0.finish();
    }

    pub(crate) fn next(&mut self) -> Option<i64> {
        self.0.next().map(|d| d.value() as i64)
    }
}

/// Runs `write`, raising a full disk or `temp_file_limit` as
/// pg_cubelet's, with what to change.
fn guarded(write: impl FnOnce()) {
    PgTryBuilder::new(AssertUnwindSafe(write))
        .catch_when(PgSqlErrorCode::ERRCODE_DISK_FULL, sort_stopped)
        .catch_when(
            PgSqlErrorCode::ERRCODE_CONFIGURATION_LIMIT_EXCEEDED,
            sort_stopped,
        )
        .execute();
}

/// What to change once a full disk (`disk_full`) or the limit that
/// `message` names stopped a sort.
fn stopped_hint(
    disk_full: bool,
    message: &str,
) -> &'static str {
    if disk_full {
        "free disk space, or SET temp_tablespaces to a tablespace on \
         a larger disk (ALTER SYSTEM or ALTER DATABASE for the \
         auto_maintain worker); then run the failed statement again"
    } else if message.contains("temp_file_limit") {
        "SET temp_file_limit = -1 (superuser; ALTER SYSTEM or ALTER \
         DATABASE for the auto_maintain worker), or to more than the \
         larger of the build's two sorts takes: its records, about \
         30 bytes a row plus dimensions / 8 (126 at 768 dimensions, \
         21 more with a filter column); before them the k-means \
         sample past its first batch (250 rows a list in all), at \
         most 4 bytes a dimension a row; then run the failed \
         statement again"
    } else {
        "the message says which limit stopped the sort: raise it, \
         then run the failed statement again"
    }
}

fn sort_stopped(caught: CaughtError) {
    let report = match &caught {
        CaughtError::PostgresError(e)
        | CaughtError::ErrorReport(e)
        | CaughtError::RustPanic { ereport: e, .. } => e,
    };
    let code = report.sql_error_code();
    let hint = stopped_hint(
        code == PgSqlErrorCode::ERRCODE_DISK_FULL,
        report.message(),
    );
    let mut error = crate::errors::SqlError::new(
        code,
        format!(
            "pg_cubelet: the build's sort stopped: {}",
            report.message()
        ),
    )
    .hint(hint);
    error.detail = report.detail().map(str::to_string);

    error.raise()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        tid: (u32, u16),
        fval: i64,
        fnull: bool,
    ) -> ListRecord<'static> {
        ListRecord {
            code: Cow::Owned(vec![1, 2, 3, 250, 7, 9, 0, 255]),
            rnorm: 1.5,
            dot: -0.25,
            rc: f32::MIN_POSITIVE,
            tid,
            fval,
            fnull,
        }
    }

    #[test]
    fn a_record_decodes_as_encoded() {
        for has_filter in [false, true] {
            let r = record((70_000, 291), -5, true);
            let n = FIXED_BYTES + 8 + 9 * usize::from(has_filter);
            let mut bytes = vec![0; n];
            encode(12, &r, has_filter, &mut bytes);
            let (list, back) = decode(&bytes, 8, has_filter);
            assert_eq!(list, 12);
            assert_eq!(back.code, r.code);
            assert_eq!(
                (back.rnorm, back.dot, back.rc, back.tid),
                (r.rnorm, r.dot, r.rc, r.tid)
            );
            if has_filter {
                assert_eq!((back.fval, back.fnull), (-5, true));
            } else {
                assert_eq!((back.fval, back.fnull), (0, false));
            }
        }
    }

    /// The hint names what stopped the sort: the disk whatever the
    /// message says, `temp_file_limit`, else the message's limit.
    #[test]
    fn a_stopped_sort_hints_at_what_stopped_it() {
        let limit = "temporary file size exceeds \"temp_file_limit\"";
        let full = "could not write to file: No space left on device";

        for (disk_full, message, says) in [
            (true, full, "free disk space"),
            (true, limit, "free disk space"),
            (false, limit, "SET temp_file_limit = -1"),
            (false, "another limit", "the message says which limit"),
        ] {
            let hint = stopped_hint(disk_full, message);
            assert!(hint.starts_with(says), "{message}: {hint}");
            assert!(
                hint.ends_with("then run the failed statement again"),
                "{hint}"
            );
        }
    }

    /// The bytes sort as (list, block, offset).
    #[test]
    fn records_sort_by_list_then_tid() {
        let keys = [
            (0, (0, 1)),
            (0, (0, 2)),
            (0, (1, 1)),
            (0, (256, 1)),
            (1, (0, 1)),
            (256, (0, 0)),
        ];
        let bytes: Vec<Vec<u8>> = keys
            .iter()
            .map(|&(list, tid)| {
                let mut b = vec![0; FIXED_BYTES + 8];
                encode(list, &record(tid, 0, false), false, &mut b);
                b
            })
            .collect();
        assert!(bytes.is_sorted());
    }
}
