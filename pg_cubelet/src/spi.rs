//! Reading the rows of the extension's own SPI queries. A column
//! such a query selects is there and of its type, so a miss is a
//! can't-happen internal error that names the column.

#![forbid(unsafe_code)]

use pgrx::{FromDatum, IntoDatum, spi::SpiHeapTupleData};

/// Column `name` of `row`; NULL is `None`. A panic names the
/// caller's line, so the query too.
#[track_caller]
pub(crate) fn opt<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> Option<T> {
    match row.get_by_name(name) {
        Ok(value) => value,
        // internal: the query selects `name` as a `T`.
        Err(e) => panic!("pg_cubelet: reading column {name}: {e}"),
    }
}

/// Column `name` of `row`, which the query never leaves NULL.
#[track_caller]
pub(crate) fn col<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> T {
    match opt(row, name) {
        Some(value) => value,
        // internal: the query never leaves `name` NULL.
        None => panic!("pg_cubelet: column {name} is NULL"),
    }
}
